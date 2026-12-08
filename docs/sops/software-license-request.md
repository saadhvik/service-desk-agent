---
title: Software licence request
version: 1
team: business-apps
error_codes: LICENSE_SEAT_UNAVAILABLE
---
# Software licence request

**Symptoms:** user asks for access to a paid application, or the application says no licence seat is available (LICENSE_SEAT_UNAVAILABLE).

## Steps
1. Run `verify_ad_group` to check the user's department and whether they are already in the application's access group.
2. If the application is on the pre-approved list for that department, start `trigger_license_workflow` with the application name and cost centre.
3. Anything not pre-approved needs manager approval in the workflow before a seat is assigned.
4. If no seats are left, the workflow raises a purchase request; tell the user the expected wait.

**Mutating action:** assigning a seat needs approval.
