---
title: Reporting dashboard not loading or showing stale data
version: 1
team: business-apps
error_codes: DASHBOARD_REFRESH_FAILED
---
# Reporting dashboard not loading or showing stale data

**Symptoms:** a business dashboard shows an error tile, spins forever, or shows numbers from a previous day; refresh history says DASHBOARD_REFRESH_FAILED.

## Steps
1. Check the dataset's last successful refresh time. If it failed, the usual cause is an expired credential on the data source connection.
2. Check whether the source database is reachable. Database errors such as SQLSTATE 53300 (too many connections) or 57P01 (admin shutdown) point to the database team, not the dashboard owner.
3. If only one user is affected, check their access with `verify_ad_group`; row-level security hides data from users outside the right group.
4. Escalate to business-apps with the refresh error text.
