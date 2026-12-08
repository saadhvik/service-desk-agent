---
title: Password reset
version: 1
team: tier-1
error_codes: PASSWORD_EXPIRED
---
# Password reset

**Symptoms:** user forgot their password or it expired (PASSWORD_EXPIRED).

## Steps
1. Point the user to self-service reset first; it is faster and needs no agent.
2. If self-service fails, verify identity with the second factor on file.
3. Run `verify_ad_group` to confirm the account is active.
4. Issue a temporary password that must be changed at next sign-in.

**Mutating action:** issuing a temporary password needs approval.
