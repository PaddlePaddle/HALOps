#!/bin/bash
# CPU-side dispatcher for the HALOps GPU unit test (runs on the x86 self-hosted
# GitHub runner, as the NON-ROOT runner user).
#
# NO GitHub secrets are used. Loop credentials live in a root-only config file
# that only the setuid-root helper (/opt/mnt/halops-ci/halops_loop) can read.
# This script merely INVOKES the helper (submit/get/stop); it never sees the
# AK/SK. The helper hardcodes project/image/card/launchCommand, so fork PR code
# that runs this script can trigger a job but cannot redirect it or steal creds.
#
# PUBLIC-repo variant (PaddlePaddle/HALOps): the target repo is cloned in the
# container over HTTPS with NO credential (public repo, no PAT needed).
#
# Exit: 0=pass 1=fail(SUCCEEDED/FAILED/STOPPED/timeout) 2=config/env error
set -uo pipefail
unset http_proxy https_proxy

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "[FATAL] $*" >&2; exit 2; }

# setuid-root helper, reached through the world-traversable bind mount (the
# runner user cannot traverse /root). Override with HALOPS_LOOP_BIN if needed.
HELPER="${HALOPS_LOOP_BIN:-/opt/mnt/halops-ci/halops_loop}"
[ -x "${HELPER}" ] || die "找不到可执行的 helper: ${HELPER}"

TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-9000}"
POLL_INTERVAL="${POLL_INTERVAL:-30}"

# The real GitHub repo to clone INSIDE the GPU container. For a fork PR the head
# lives in the fork, so prefer the fork's clone URL + head SHA when set; fall
# back to the public HALOps repo. No PAT — the repo is public.
TARGET_REPO="${HALOPS_REPO_URI:-${GITHUB_HEADRepositoryCloneURL:-${GITHUB_SERVER_URL:-https://github.com}/${GITHUB_REPOSITORY:-PaddlePaddle/HALOps}.git}}"
TARGET_BRANCH="${HALOPS_BRANCH:-${GITHUB_HEAD_REF:-${GITHUB_REF_NAME:-main}}}"
TARGET_COMMIT="${HALOPS_COMMIT:-${GITHUB_SHA:-HEAD}}"

# ---- helper wrapper (output: first line "HTTP <code>", then body) ----
call_helper() {
    local out rc
    out="$("${HELPER}" "$@" 2>&1)"; rc=$?
    if [ "${rc}" -ne 0 ]; then API_CODE=0; API_BODY="${out}"; return 1; fi
    API_CODE="$(printf '%s\n' "${out}" | head -1 | awk '{print $2}')"
    API_BODY="$(printf '%s\n' "${out}" | tail -n +2)"
    return 0
}

json_get() {
    python3 -c '
import json,sys
raw=sys.argv[1]; paths=sys.argv[2:]
try: data=json.loads(raw)
except Exception: sys.exit(0)
def get(o,p):
    cur=o
    for k in p.split("."):
        if isinstance(cur,dict) and k in cur: cur=cur[k]
        elif isinstance(cur,list) and k.isdigit() and int(k)<len(cur): cur=cur[int(k)]
        else: return None
    return cur
for p in paths:
    v=get(data,p)
    if v not in (None,""):
        print(v if not isinstance(v,(dict,list)) else json.dumps(v,ensure_ascii=False)); break
' "$@"
}

status_class() {
    case "$1" in
        SUCCEEDED|SUCCESS|SUCCESSFUL|FINISHED) echo success ;;
        FAILED|FAIL|STOPPED|TERMINATED|KILLED|CANCELLED|EXPIRED) echo fail ;;
        QUEUED|RUNNING|PENDING|SUBMITTING|CREATING|SCHEDULING|STARTING|STOPPING) echo pending ;;
        *) echo unknown ;;
    esac
}

# Echo the GPU-side log into THIS step's stdout so the full build+pytest output
# shows up in the GitHub Actions page. The runner user cannot traverse /root, so
# the default path goes through the world-traversable bind mount
# (/opt/mnt/halops-ci -> pfsl3space/ci/halops). Override with HALOPS_LOG_DIR.
GPU_LOG_DIR="${HALOPS_LOG_DIR:-/opt/mnt/halops-ci/log}"
dump_gpu_log() {
    local newest
    newest="$(ls -t "${GPU_LOG_DIR}"/*.log 2>/dev/null | head -1)"
    if [ -z "${newest}" ]; then
        echo "[HINT] 未在 ${GPU_LOG_DIR} 找到 GPU 日志(作业可能未产生日志, 或 runner 用户无读权限)"
        return 0
    fi
    if [ ! -r "${newest}" ]; then
        echo "[HINT] GPU 日志存在但当前用户不可读: ${newest}"
        return 0
    fi
    echo "==================== GPU 日志 (${newest}) ===================="
    cat "${newest}"
    echo "==================== GPU 日志结束 ===================="
}

log "helper(签名/提交, setuid root): ${HELPER}"
log "真实目标(GitHub, 容器内 clone): ${TARGET_REPO}@${TARGET_COMMIT} (branch ${TARGET_BRANCH})"

# ---- Submit (helper builds payload + signs; creds never leave the helper) ----
if ! call_helper submit "${TARGET_REPO}" "${TARGET_BRANCH}" "${TARGET_COMMIT}"; then
    echo "[FAIL] 提交请求失败: ${API_BODY}" >&2; exit 1
fi
log "提交响应 HTTP ${API_CODE}"
case "${API_CODE}" in
    200|201) ;;
    401) echo "[FAIL] 鉴权失败: ${API_BODY}" >&2; exit 1 ;;
    *)   echo "[FAIL] 提交未成功(HTTP ${API_CODE}): ${API_BODY}" >&2; exit 1 ;;
esac
TRAIN_ID="$(json_get "${API_BODY}" data.trainingJobId data.trainId data.id)"
[ -n "${TRAIN_ID}" ] || { echo "[FAIL] 未解析到 trainId: ${API_BODY}" >&2; exit 1; }
log "已提交, trainId=${TRAIN_ID}"

# ---- Poll ----
START_TS=$(date +%s); LAST_STATUS=""
while true; do
    ELAPSED=$(( $(date +%s) - START_TS ))
    if [ "${ELAPSED}" -ge "${TIMEOUT_SECONDS}" ]; then
        echo "[FAIL] 等待终态超时(${TIMEOUT_SECONDS}s), 最后状态: ${LAST_STATUS:-未知}" >&2
        "${HELPER}" stop "${TRAIN_ID}" >/dev/null 2>&1 || true
        dump_gpu_log; exit 1
    fi
    if ! call_helper get "${TRAIN_ID}"; then
        log "查询异常: ${API_BODY}"; sleep "${POLL_INTERVAL}"; continue
    fi
    [ "${API_CODE}" = "200" ] || { log "查询 HTTP ${API_CODE}: ${API_BODY:0:200}"; sleep "${POLL_INTERVAL}"; continue; }
    STATUS="$(json_get "${API_BODY}" data.status status)"
    if [ "${STATUS}" != "${LAST_STATUS}" ]; then
        log "状态: ${LAST_STATUS:-<初始>} -> ${STATUS:-<空>}(${ELAPSED}s)"; LAST_STATUS="${STATUS}"
    fi
    case "$(status_class "${STATUS}")" in
        success) log "终态 ${STATUS}, 耗时 ${ELAPSED}s"; dump_gpu_log; echo "[PASS] trainId=${TRAIN_ID}"; exit 0 ;;
        fail)    echo "[FAIL] 终态 ${STATUS}, trainId=${TRAIN_ID}" >&2; \
                 LURL="$(json_get "${API_BODY}" data.logUrl)"; [ -n "${LURL}" ] && echo "[HINT] Loop 日志: ${LURL}" >&2; \
                 dump_gpu_log; exit 1 ;;
    esac
    sleep "${POLL_INTERVAL}"
done
