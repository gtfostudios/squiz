//! SSRF-hardened HTTP URL fetcher for `POST /convert-url`.
//! Validates every resolved IP inside a custom `reqwest::dns::Resolve` hook (eliminates DNS-rebinding TOCTOU)
//! and streams responses with a strict `max_file_bytes` ceiling + 5-hop manual redirect loop.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy;
use reqwest::Client;
use url::Url;

use crate::types::SquizError;

/// DNS resolver wrapper that rejects private, loopback, link-local, multicast, and reserved IPs
/// at connect time so DNS rebinding between pre-check and connect is impossible.
#[derive(Debug, Default)]
struct SafePublicDnsResolver;

impl Resolve for SafePublicDnsResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            let lower = host.to_ascii_lowercase();
            if lower == "localhost"
                || lower == "localhost.localdomain"
                || lower.ends_with(".local")
                || lower.ends_with(".lan")
            {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "Blocked private or local hostname",
                ))
                    as Box<dyn std::error::Error + Send + Sync>);
            }

            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0))
                .await
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
                .collect();

            if addrs.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "Could not resolve hostname",
                ))
                    as Box<dyn std::error::Error + Send + Sync>);
            }

            for addr in &addrs {
                if !is_public_ip(addr.ip()) {
                    return Err(Box::new(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "Blocked private, loopback, or reserved network address",
                    ))
                        as Box<dyn std::error::Error + Send + Sync>);
                }
            }

            let iter: Addrs = Box::new(addrs.into_iter());
            Ok(iter)
        })
    }
}

pub fn build_safe_http_client() -> Result<Client, SquizError> {
    Client::builder()
        .redirect(Policy::none())
        .timeout(Duration::from_secs(20))
        .connect_timeout(Duration::from_secs(8))
        .dns_resolver(Arc::new(SafePublicDnsResolver))
        .user_agent("squiz/0.2")
        .build()
        .map_err(|e| SquizError::internal(format!("Failed building HTTP client: {e}")))
}

pub async fn fetch_public_url(
    client: &Client,
    raw_url: &str,
    max_file_bytes: usize,
) -> Result<(String, String, String, Vec<u8>), SquizError> {
    let mut current = validate_url_syntax(raw_url)?;

    for _ in 0..5 {
        // Explicit host pre-check for immediate 403 error messages on literal IPs/localhost
        check_host_syntax(&current)?;

        let resp = client
            .get(current.as_str())
            .header("Accept", "text/html,application/pdf,image/*,*/*;q=0.8")
            .send()
            .await
            .map_err(classify_reqwest_error)?;

        let status = resp.status();
        if status.is_redirection() {
            if let Some(loc) = resp.headers().get(reqwest::header::LOCATION) {
                if let Ok(loc_str) = loc.to_str() {
                    current = current
                        .join(loc_str)
                        .map_err(|_| SquizError::bad_gateway("Invalid redirect Location URL."))?;
                    continue;
                }
            }
        }

        if status.as_u16() >= 400 {
            return Err(SquizError::bad_gateway(format!(
                "Remote URL returned HTTP {}.",
                status.as_u16()
            )));
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("text/html")
            .to_string();

        if let Some(cl) = resp.content_length() {
            if cl as usize > max_file_bytes {
                return Err(SquizError::payload_too_large(format!(
                    "Remote file exceeds {} bytes limit.",
                    max_file_bytes
                )));
            }
        }

        let mut bytes = Vec::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res
                .map_err(|e| SquizError::bad_gateway(format!("Error reading remote URL: {e}")))?;
            if bytes.len() + chunk.len() > max_file_bytes {
                return Err(SquizError::payload_too_large(format!(
                    "Remote file exceeds {} bytes limit.",
                    max_file_bytes
                )));
            }
            bytes.extend_from_slice(&chunk);
        }

        let filename = current
            .path_segments()
            .and_then(|mut segs| segs.next_back())
            .filter(|s| !s.is_empty())
            .unwrap_or("remote.html")
            .to_string();

        return Ok((current.to_string(), filename, content_type, bytes));
    }

    Err(SquizError::bad_gateway(
        "Too many redirects while fetching URL.",
    ))
}

fn validate_url_syntax(raw_url: &str) -> Result<Url, SquizError> {
    let parsed =
        Url::parse(raw_url.trim()).map_err(|_| SquizError::bad_request("Invalid URL syntax."))?;
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return Err(SquizError::bad_request(
            "Only http:// and https:// URLs are supported.",
        ));
    }
    check_host_syntax(&parsed)?;
    Ok(parsed)
}

fn check_host_syntax(parsed: &Url) -> Result<(), SquizError> {
    let host = parsed
        .host_str()
        .ok_or_else(|| SquizError::bad_request("Invalid URL hostname."))?;
    let lower = host.to_ascii_lowercase();
    if lower == "localhost"
        || lower == "localhost.localdomain"
        || lower.ends_with(".local")
        || lower.ends_with(".lan")
    {
        return Err(SquizError::forbidden("Blocked private or local hostname."));
    }
    if let Ok(ip) = host
        .trim_matches(|c| c == '[' || c == ']')
        .parse::<IpAddr>()
    {
        if !is_public_ip(ip) {
            return Err(SquizError::forbidden(
                "Blocked private, loopback, or reserved network address.",
            ));
        }
    }
    Ok(())
}

fn classify_reqwest_error(err: reqwest::Error) -> SquizError {
    let msg = format!("{err:?}");
    if msg.contains("Blocked private") {
        return SquizError::forbidden("Blocked private, loopback, or reserved network address.");
    }
    SquizError::bad_gateway(format!("Failed to fetch remote URL: {err}"))
}

fn is_public_ip(ip: IpAddr) -> bool {
    !is_private_or_reserved(ip)
}

/// Normalize IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) back to IPv4 before checking ranges.
fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6
            .to_ipv4_mapped()
            .map(IpAddr::V4)
            .unwrap_or(IpAddr::V6(v6)),
        v4 => v4,
    }
}

/// Strict SSRF bogon classifier: blocks RFC 1918, loopback, link-local, CGNAT (`100.64.0.0/10`),
/// `0.0.0.0/8`, IETF documentation/benchmark ranges, multicast, broadcast/reserved (`240/4`),
/// IPv6 ULA (`fc00::/7`), link-local (`fe80::/10`), site-local (`fec0::/10`), and `2001:db8::/32`.
fn is_private_or_reserved(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => {
            let [a, b, c, _] = v4.octets();
            v4.is_private()
                || v4.is_loopback()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_multicast()
                || v4.is_broadcast()
                || v4.is_documentation()
                || a == 0
                || a >= 240
                || (a == 100 && (64..=127).contains(&b))
                || (a == 192 && b == 0 && c == 0)
                || (a == 198 && (b == 18 || b == 19))
        }
        IpAddr::V6(v6) => {
            let segs = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (segs[0] & 0xfe00) == 0xfc00
                || (segs[0] & 0xffc0) == 0xfe80
                || (segs[0] & 0xffc0) == 0xfec0
                || (segs[0] == 0x2001 && segs[1] == 0x0db8)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_blocks_private_and_bogon_ips() {
        for blocked in [
            "127.0.0.1",
            "::1",
            "::ffff:127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.10",
            "::ffff:192.168.1.10",
            "100.64.0.1",
            "169.254.169.254",
            "0.0.0.1",
            "192.0.2.1",
            "198.18.0.1",
            "224.0.0.1",
            "240.0.0.1",
            "fc00::1",
            "fe80::1",
            "2001:db8::1",
            "ff02::1",
        ] {
            let ip: IpAddr = blocked.parse().expect("valid ip");
            assert!(!is_public_ip(ip), "expected blocked: {blocked}");
        }

        for allowed in [
            "1.1.1.1",
            "8.8.8.8",
            "93.184.216.34",
            "2606:4700:4700::1111",
        ] {
            let ip: IpAddr = allowed.parse().expect("valid ip");
            assert!(is_public_ip(ip), "expected public: {allowed}");
        }
    }
}
