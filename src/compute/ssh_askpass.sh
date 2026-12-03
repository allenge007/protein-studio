#!/bin/sh
# SSH captures this stdout privately; never invoke with a real credential for logging.
case "${SSH_ASKPASS_PROMPT-}" in
    confirm|none) exit 1 ;;
esac
case "${1-}" in
    *[Pp]assword*) ;;
    *) exit 1 ;;
esac

if [ -n "${CLUSTER_SSH_PASSWORD_FILE-}" ]; then
    password=
    if ! IFS= read -r password < "$CLUSTER_SSH_PASSWORD_FILE"; then
        [ -n "$password" ] || exit 1
    fi
    printf '%s\n' "$password"
elif [ "${SSHPASS+x}" = x ]; then
    printf '%s\n' "$SSHPASS"
else
    exit 1
fi
