//! Shared HTTP wire types and error responses for `squiz` (`/health`, `/formats`, `/convert`, `/convert-url`).

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertMode {
    Auto,
    Fast,
    Ocr,
}

impl ConvertMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" => Self::Fast,
            "ocr" => Self::Ocr,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OcrBoxOut {
    pub text: String,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PageResult {
    pub page: usize,
    pub method: String,
    pub chars: usize,
    pub words: usize,
    pub confidence: Option<f64>,
    pub markdown: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boxes: Option<Vec<OcrBoxOut>>,
}

#[derive(Debug, Clone)]
pub struct DocumentOutput {
    pub markdown: String,
    pub pages: Vec<PageResult>,
    pub total_pages: usize,
    pub processed_pages: usize,
    pub method: String,
    pub avg_confidence: Option<f64>,
    pub detected_ext: String,
    pub title: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub ok: bool,
    pub status: &'static str,
    pub service: &'static str,
    pub engine: &'static str,
    pub compute: String,
    pub max_file_bytes: usize,
    pub max_pdf_pages: usize,
    pub uptime_seconds: f64,
    pub active_jobs: usize,
    pub ocr_models_loaded: bool,
}

#[derive(Debug, Serialize)]
pub struct FormatsResponse {
    pub ok: bool,
    pub max_file_bytes: usize,
    pub max_pdf_pages: usize,
    pub formats: BTreeMap<&'static str, Vec<&'static str>>,
}

#[derive(Debug, Serialize)]
pub struct ConvertMetadata {
    pub total_pages: usize,
    pub processed_pages: usize,
    pub input_bytes: usize,
    pub chars: usize,
    pub words: usize,
    pub avg_confidence: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ConvertResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    pub filename: String,
    pub detected_ext: String,
    pub method: String,
    pub markdown: String,
    pub text: String,
    pub metadata: ConvertMetadata,
    pub latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pages: Option<Vec<PageResult>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub toc: Option<Vec<scribbly_md::TocEntry>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plain_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunks: Option<Vec<scribbly_md::MarkdownChunk>>,
}

#[derive(Debug)]
pub struct SquizError {
    pub status: StatusCode,
    pub detail: String,
}

impl SquizError {
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            detail: msg.into(),
        }
    }

    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            detail: msg.into(),
        }
    }

    pub fn payload_too_large(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            detail: msg.into(),
        }
    }

    pub fn unsupported_media(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            detail: msg.into(),
        }
    }

    pub fn bad_gateway(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            detail: msg.into(),
        }
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            detail: msg.into(),
        }
    }
}

impl IntoResponse for SquizError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({ "detail": self.detail });
        (self.status, Json(body)).into_response()
    }
}
