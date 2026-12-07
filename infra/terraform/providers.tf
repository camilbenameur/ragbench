# Every service is pointed at the emulator. The credentials are the fixed fake pair the emulator
# accepts; nothing here can authenticate against a real AWS account, and `endpoint` only accepts
# loopback URLs (see variables.tf).
provider "aws" {
  region     = var.region
  access_key = "test"
  secret_key = "test"

  skip_credentials_validation = true
  skip_metadata_api_check     = true
  skip_requesting_account_id  = true
  s3_use_path_style           = true

  endpoints {
    s3             = var.endpoint
    sqs            = var.endpoint
    dynamodb       = var.endpoint
    secretsmanager = var.endpoint
    iam            = var.endpoint
    sts            = var.endpoint
    cloudwatchlogs = var.endpoint
  }
}
