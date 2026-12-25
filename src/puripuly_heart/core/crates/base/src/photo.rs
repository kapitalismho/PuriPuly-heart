#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhotoStatus {
    pub route: Option<&'static str>,
    pub remaining: Option<i64>,
    pub allowance: Option<i64>,
    pub helium_remaining: Option<i64>,
    pub coordinates: Option<&'static str>,
    pub testing: bool,
}
