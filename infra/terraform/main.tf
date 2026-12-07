locals {
  prefix = "ragbench-${var.env}"
}

# ---------------------------------------------------------------- S3

resource "aws_s3_bucket" "corpus" {
  bucket = "${local.prefix}-corpus"
  # the emulator holds throw-away data: let `terraform destroy` empty the bucket
  force_destroy = true
}

resource "aws_s3_bucket_versioning" "corpus" {
  bucket = aws_s3_bucket.corpus.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket" "reports" {
  bucket        = "${local.prefix}-reports"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "corpus" {
  bucket                  = aws_s3_bucket.corpus.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_public_access_block" "reports" {
  bucket                  = aws_s3_bucket.reports.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ---------------------------------------------------------------- SQS (ingestion tasks)

resource "aws_sqs_queue" "ingest_dlq" {
  name                      = "${local.prefix}-ingest-dlq"
  message_retention_seconds = 1209600
}

resource "aws_sqs_queue" "ingest" {
  name                       = "${local.prefix}-ingest"
  visibility_timeout_seconds = 300
  receive_wait_time_seconds  = 5

  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.ingest_dlq.arn
    maxReceiveCount     = var.queue_max_receive_count
  })
}

resource "aws_sqs_queue_redrive_allow_policy" "ingest_dlq" {
  queue_url = aws_sqs_queue.ingest_dlq.id

  redrive_allow_policy = jsonencode({
    redrivePermission = "byQueue"
    sourceQueueArns   = [aws_sqs_queue.ingest.arn]
  })
}

# ---------------------------------------------------------------- DynamoDB (request log)

resource "aws_dynamodb_table" "requests" {
  name         = "${local.prefix}-requests"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "request_id"

  attribute {
    name = "request_id"
    type = "S"
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }
}

# ---------------------------------------------------------------- Secrets Manager

resource "aws_secretsmanager_secret" "llm_key" {
  name                    = "${local.prefix}/llm-api-key"
  description             = "API key of the LLM provider (a placeholder in the emulator)"
  recovery_window_in_days = 0
}

# A placeholder: the real key is never written in Terraform state or code.
resource "aws_secretsmanager_secret_version" "llm_key" {
  secret_id     = aws_secretsmanager_secret.llm_key.id
  secret_string = "placeholder-not-a-real-key"

  lifecycle {
    ignore_changes = [secret_string]
  }
}

# ---------------------------------------------------------------- CloudWatch Logs

resource "aws_cloudwatch_log_group" "app" {
  name              = "/ragbench/${var.env}/app"
  retention_in_days = var.log_retention_days
}

# ---------------------------------------------------------------- IAM (least privilege, not enforced by the emulator)
#
# This policy is the *runtime* role: what `serve`, `ask`, `aws worker` and the eval upload call
# (tests/test_infra_files.py checks every runtime call against it). The operator commands
# `aws check` additionally needs sqs:GetQueueAttributes on both queues, dynamodb:DescribeTable, secretsmanager:DescribeSecret and s3:ListBucket on both buckets; it
# is meant to be run with operator credentials, not with this role.

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "app" {
  statement {
    sid       = "ReadWriteCorpusSnapshots"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${aws_s3_bucket.corpus.arn}/*"]
  }
  statement {
    sid       = "ListCorpusBucket"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.corpus.arn]
  }
  # push_report uploads only when the object differs, which needs a HEAD (s3:GetObject) and,
  # to get a 404 instead of a 403 for a missing key, s3:ListBucket.
  statement {
    sid       = "ReadWriteReports"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${aws_s3_bucket.reports.arn}/*"]
  }
  statement {
    sid       = "ListReportsBucket"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.reports.arn]
  }
  statement {
    sid       = "ConsumeAndProduceIngestTasks"
    actions   = ["sqs:SendMessage", "sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:ChangeMessageVisibility", "sqs:GetQueueUrl"]
    resources = [aws_sqs_queue.ingest.arn]
  }
  statement {
    sid       = "WriteRequestLog"
    actions   = ["dynamodb:PutItem", "dynamodb:GetItem"]
    resources = [aws_dynamodb_table.requests.arn]
  }
  statement {
    sid       = "ReadLlmKey"
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [aws_secretsmanager_secret.llm_key.arn]
  }
  statement {
    sid       = "WriteLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.app.arn}:*"]
  }
}

resource "aws_iam_role" "app" {
  name               = "${local.prefix}-app"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

resource "aws_iam_policy" "app" {
  name   = "${local.prefix}-app"
  policy = data.aws_iam_policy_document.app.json
}

resource "aws_iam_role_policy_attachment" "app" {
  role       = aws_iam_role.app.name
  policy_arn = aws_iam_policy.app.arn
}
