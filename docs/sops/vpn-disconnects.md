---
title: VPN drops or fails to connect
version: 1
team: network
error_codes: VPN_TLS_HANDSHAKE_FAILED, 809
---
# VPN drops or fails to connect

**Symptoms:** VPN client disconnects every few minutes, hangs on "connecting", or shows error 809 or VPN_TLS_HANDSHAKE_FAILED.

## Steps
1. Ask whether other users at the same site report the same problem. Three or more reports within 15 minutes means a likely outage: link the ticket to the open parent incident instead of troubleshooting one machine.
2. Check the client version. Versions older than the current supported release fail the TLS handshake after the gateway certificate rotation.
3. Ask the user to switch networks (phone hotspot). If the VPN works there, the problem is the home or hotel network blocking UDP 500/4500.
4. Collect the client log and run `fetch_known_error_kb` with the error code.
5. Still failing on a supported client and an open network: escalate to network with the log.
