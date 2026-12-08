---
title: MFA device reset
version: 1
team: identity
error_codes: MFA_FACTOR_NOT_FOUND
---
# MFA device reset

**Symptoms:** user has a new or lost phone and cannot complete multi-factor sign-in; error MFA_FACTOR_NOT_FOUND.

## Steps
1. MFA resets are the most common social-engineering target. Verify identity by video call with photo ID, or in person. Never reset based on a ticket, chat or email alone.
2. Run `verify_ad_group` to confirm the account and the user's manager.
3. Remove the old factor and send an enrolment link to the user's registered work address only.
4. Notify the user's manager that a reset happened.

**Mutating action:** removing a factor needs approval.
