output "corpus_bucket" {
  value = aws_s3_bucket.corpus.bucket
}

output "reports_bucket" {
  value = aws_s3_bucket.reports.bucket
}

output "ingest_queue_url" {
  value = aws_sqs_queue.ingest.url
}

output "ingest_dlq_url" {
  value = aws_sqs_queue.ingest_dlq.url
}

output "requests_table" {
  value = aws_dynamodb_table.requests.name
}

output "llm_secret_name" {
  value = aws_secretsmanager_secret.llm_key.name
}

output "log_group" {
  value = aws_cloudwatch_log_group.app.name
}

output "app_role_arn" {
  value = aws_iam_role.app.arn
}
