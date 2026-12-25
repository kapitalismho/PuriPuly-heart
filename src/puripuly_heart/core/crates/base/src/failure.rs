use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureCategory {
    Authentication,
    Authorization,
    Configuration,
    Connectivity,
    Internal,
    InvalidInput,
    Persistence,
    Provider,
    Quota,
    RateLimit,
    Timeout,
    Unavailable,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Failure {
    pub id: String,
    pub component: String,
    pub operation: String,
    pub code: String,
    pub category: FailureCategory,
    pub status: Option<u16>,
    pub retry_after_ms: Option<u64>,
    pub fields: BTreeMap<String, serde_json::Value>,
    pub causes: Vec<Failure>,
}

impl Failure {
    pub fn new(component: &str, operation: &str, code: &str, category: FailureCategory) -> Self {
        Self {
            id: Uuid::new_v4().simple().to_string(),
            component: component.to_owned(),
            operation: operation.to_owned(),
            code: code.to_owned(),
            category,
            status: None,
            retry_after_ms: None,
            fields: BTreeMap::new(),
            causes: Vec::new(),
        }
    }

    pub fn with(mut self, name: &str, value: impl Into<serde_json::Value>) -> Self {
        self.fields.insert(name.to_owned(), value.into());
        self
    }

    pub fn because(mut self, cause: Failure) -> Self {
        self.causes.push(cause);
        self
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{}.{}: {} [{}]",
            self.component, self.operation, self.code, self.id
        )
    }
}

impl std::error::Error for Failure {}
