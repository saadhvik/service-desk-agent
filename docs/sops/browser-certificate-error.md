---
title: Browser certificate errors on internal sites
version: 1
team: endpoint
error_codes: ERR_CERT_AUTHORITY_INVALID, ERR_CERT_DATE_INVALID, NET::ERR_CERT_COMMON_NAME_INVALID
---
# Browser certificate errors on internal sites

**Symptoms:** browser shows ERR_CERT_AUTHORITY_INVALID, ERR_CERT_DATE_INVALID or NET::ERR_CERT_COMMON_NAME_INVALID when opening an internal site.

## Steps
1. ERR_CERT_AUTHORITY_INVALID on a company laptop usually means the internal root certificate is missing. Check the device is enrolled in device management; unenrolled devices do not receive the root certificate.
2. ERR_CERT_DATE_INVALID: check the laptop clock first. A clock that is days off makes valid certificates look expired.
3. If many users see the error on the same site at once, the site's certificate has probably expired: link to the parent incident and notify the site owner.
4. Never tell users to click through the warning.
5. Run `fetch_known_error_kb` with the exact error string.
