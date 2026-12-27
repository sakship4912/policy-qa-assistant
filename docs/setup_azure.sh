#!/usr/bin/env bash
# One-time Azure setup for policy-qa-assistant. Run it in Azure Cloud Shell (Bash).
# Safe to run again. It reuses the group, environment and GitHub identity that
# the retail-analytics-bigquery project already created.
set -euo pipefail

OWNER=sakship4912
REPO=policy-qa-assistant
BRANCH=azure-deploy
APP=policy-qa
GROUP=return-buyer-rg
ENVIRONMENT=return-buyer-env
IDENTITY=return-buyer-github

echo "1/3 Checking the shared environment"
az containerapp env show -n "$ENVIRONMENT" -g "$GROUP" --output none
CLIENT_ID=$(az ad app list --display-name "$IDENTITY" --query "[0].appId" -o tsv)
[ -n "$CLIENT_ID" ] || { echo "Identity $IDENTITY not found. Run the retail project's setup first."; exit 1; }

echo "2/3 Creating the app with a sample image (GitHub replaces it on the first deployment)"
if ! az containerapp show -n "$APP" -g "$GROUP" --output none 2>/dev/null; then
  az containerapp create -n "$APP" -g "$GROUP" --environment "$ENVIRONMENT" \
    --image mcr.microsoft.com/k8se/quickstart:latest \
    --ingress external --target-port 8080 \
    --cpu 0.5 --memory 1Gi --min-replicas 0 --max-replicas 1 --output none
fi
read -rsp "Paste your Gemini API key (it stays hidden), then press Enter: " KEY; echo
[ -n "$KEY" ] || { echo "No key entered."; exit 1; }
az containerapp secret set -n "$APP" -g "$GROUP" --secrets "gemini-key=$KEY" --output none
unset KEY
az containerapp update -n "$APP" -g "$GROUP" --set-env-vars GEMINI_API_KEY=secretref:gemini-key --output none

echo "3/3 Letting the $BRANCH branch of $OWNER/$REPO sign in without a password"
INFO=$(curl -fsS "https://api.github.com/repos/$OWNER/$REPO")
# Repositories created after 15 July 2026 include the owner and repository ids in the subject.
SUBJECT=$(jq -r --arg b "$BRANCH" 'if .created_at > "2026-07-15T23:59:59Z"
  then "repo:\(.owner.login)@\(.owner.id)/\(.name)@\(.id):ref:refs/heads/\($b)"
  else "repo:\(.full_name):ref:refs/heads/\($b)" end' <<<"$INFO")
FOUND=$(az ad app federated-credential list --id "$CLIENT_ID" --query "[?subject=='$SUBJECT'] | length(@)" -o tsv)
if [ "$FOUND" = "0" ]; then
  az ad app federated-credential create --id "$CLIENT_ID" --output none --parameters "$(jq -n --arg s "$SUBJECT" --arg n "$APP" \
    '{name:$n,issuer:"https://token.actions.githubusercontent.com",subject:$s,audiences:["api://AzureADTokenExchange"]}')"
fi

cat <<EOF

Done. Add these three at https://github.com/$OWNER/$REPO/settings/variables/actions

AZURE_CLIENT_ID        $CLIENT_ID
AZURE_TENANT_ID        $(az account show --query tenantId -o tsv)
AZURE_SUBSCRIPTION_ID  $(az account show --query id -o tsv)

App address: https://$(az containerapp show -n "$APP" -g "$GROUP" --query properties.configuration.ingress.fqdn -o tsv)
EOF
