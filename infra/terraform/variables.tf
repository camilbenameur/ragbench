variable "endpoint" {
  description = "URL of the local AWS emulator. Only loopback addresses are accepted: this configuration is never meant to reach a real AWS account."
  type        = string
  default     = "http://127.0.0.1:4566"

  validation {
    condition     = can(regex("^https?://(127\\.0\\.0\\.1|localhost)(:[0-9]+)?/?$", var.endpoint))
    error_message = "endpoint must be a loopback URL (http://127.0.0.1:PORT or http://localhost:PORT). Reach a remote emulator through an SSH tunnel."
  }
}

variable "region" {
  description = "Region name sent to the emulator."
  type        = string
  default     = "eu-west-3"
}

variable "env" {
  description = "Short environment name used in resource names."
  type        = string
  default     = "local"

  validation {
    condition     = can(regex("^[a-z0-9-]{1,16}$", var.env))
    error_message = "env must be 1 to 16 lowercase letters, digits or dashes."
  }
}

variable "log_retention_days" {
  description = "Retention of the CloudWatch log group."
  type        = number
  default     = 14
}

variable "queue_max_receive_count" {
  description = "Deliveries of one ingestion task before it is moved to the dead-letter queue."
  type        = number
  default     = 3
}

variable "request_log_ttl_days" {
  description = "Days after which a request-log item expires (DynamoDB TTL)."
  type        = number
  default     = 7
}
