---
title: Shared mailbox access
version: 1
team: collaboration
error_codes: MAILBOX_ACCESS_DENIED
---
# Shared mailbox access

**Symptoms:** user cannot open a shared mailbox or calendar; error MAILBOX_ACCESS_DENIED.

## Steps
1. Run `verify_ad_group` to see whether the user is in the mailbox's access group.
2. Access must be approved by the mailbox owner. Ask the owner in the ticket; never add access because the requester says the owner agreed.
3. After approval, add the user to the access group. Changes can take up to 60 minutes to appear.

**Mutating action:** changing group membership needs approval.
