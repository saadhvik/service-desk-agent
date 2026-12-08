---
title: SSO account lockout
version: 1
team: identity
error_codes: AUTH_ACCOUNT_LOCKED
---
# SSO account lockout

**Symptoms:** user cannot sign in to single sign-on; login page says "Your account is locked" (AUTH_ACCOUNT_LOCKED). Often follows several wrong password attempts or a password change on a phone that still uses the old password.

## Steps
1. Confirm identity with the second factor already on file. Never unlock based on a chat or email request alone.
2. Run `verify_ad_group` for the user to confirm the account exists and is active. Disabled accounts go to the identity team, not L1.
3. Check the lockout source in the identity provider logs. If the failed attempts come from an unknown country or IP, stop and escalate to security as a possible attack.
4. If the source is the user's own device (old password cached on phone or mail client), unlock the account and ask the user to update the saved password on every device.
5. Lockout recurs within 1 hour: escalate to identity with the lockout source attached.

**Mutating action:** unlocking an account needs approval.
