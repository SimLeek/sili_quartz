#!/bin/bash
# Runner dashboard on the training machine's desktop, started at login (LXDE autostart):
#   @bash /home/Bee/runs/dashboard/runner_dashboard_start.sh
# Installs itself, tools/runner_dashboard.py and tools/browser_guard.py into ~/runs/dashboard, then
# keeps four things up (each in its own restart loop, pid in ~/runs/dashboard/*.pid, a second
# start does nothing for the ones alive):
#   - the dashboard server (http://<host>:8765/, also reachable from the LAN)
#   - the browser guard (kills browsers the game opens, spares the dashboard's Firefox)
#   - Firefox on the dashboard with its own profile, window class "beerunner": openbox keeps it
#     below every other window, undecorated and maximized (a live desktop background), and
#     history/tools/minecraft.py's focus guard only closes browser classes, so it stays during sessions.
#   - unhide: maps that window again when "show desktop" or minimize-all iconifies it
# The profile sends no traffic off the machine: every non-local request goes to a dead local
# proxy (127.0.0.1:9), and updates, telemetry, safe browsing, prefetch and DNS-over-HTTPS are off.
# Usage: runner_dashboard_start.sh [install-from-dir]   (default: the directory of this script)
set -u
SRC=${1:-$(cd "$(dirname "$0")" && pwd)}
D=~/runs/dashboard
P=$D/ffprofile
PORT=8765
mkdir -p $D $P/chrome
for f in runner_dashboard.py browser_guard.py browser_guard_toggle.py runner_dashboard_start.sh; do
  [ -f "$SRC/$f" ] && [ "$SRC/$f" != "$D/$f" ] && cp "$SRC/$f" "$D/$f"
done
export DISPLAY=${DISPLAY:-:0} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/lyxauth} XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}

cat > $P/user.js <<EOF
user_pref("network.proxy.type", 1);
user_pref("network.proxy.http", "127.0.0.1");
user_pref("network.proxy.http_port", 9);
user_pref("network.proxy.ssl", "127.0.0.1");
user_pref("network.proxy.ssl_port", 9);
user_pref("network.proxy.socks", "127.0.0.1");
user_pref("network.proxy.socks_port", 9);
user_pref("network.proxy.share_proxy_settings", true);
user_pref("network.proxy.no_proxies_on", "localhost, 127.0.0.1");
user_pref("network.proxy.socks_remote_dns", true);
user_pref("network.trr.mode", 5);
user_pref("network.dns.disablePrefetch", true);
user_pref("network.prefetch-next", false);
user_pref("network.predictor.enabled", false);
user_pref("network.http.speculative-parallel-limit", 0);
user_pref("network.captive-portal-service.enabled", false);
user_pref("network.connectivity-service.enabled", false);
user_pref("app.update.auto", false);
user_pref("app.update.enabled", false);
user_pref("app.normandy.enabled", false);
user_pref("app.shield.optoutstudies.enabled", false);
user_pref("datareporting.healthreport.uploadEnabled", false);
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("toolkit.telemetry.enabled", false);
user_pref("toolkit.telemetry.unified", false);
user_pref("toolkit.telemetry.server", "");
user_pref("browser.ping-centre.telemetry", false);
user_pref("browser.safebrowsing.malware.enabled", false);
user_pref("browser.safebrowsing.phishing.enabled", false);
user_pref("browser.safebrowsing.downloads.enabled", false);
user_pref("extensions.update.enabled", false);
user_pref("extensions.getAddons.cache.enabled", false);
user_pref("extensions.blocklist.enabled", false);
user_pref("services.settings.server", "http://127.0.0.1:9/");
user_pref("security.OCSP.enabled", 0);
user_pref("security.remote_settings.crlite_filters.enabled", false);
user_pref("browser.search.update", false);
user_pref("browser.region.update.enabled", false);
user_pref("geo.enabled", false);
user_pref("dom.push.enabled", false);
user_pref("messaging-system.rsexperimentloader.enabled", false);
user_pref("browser.newtabpage.activity-stream.feeds.telemetry", false);
user_pref("browser.newtabpage.activity-stream.telemetry", false);
user_pref("browser.newtabpage.enabled", false);
user_pref("browser.aboutwelcome.enabled", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("startup.homepage_welcome_url", "");
user_pref("startup.homepage_first_run_url", "");
user_pref("datareporting.policy.firstRunURL", "");
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.sessionstore.resume_from_crash", false);
user_pref("browser.tabs.warnOnClose", false);
user_pref("browser.startup.page", 1);
user_pref("browser.startup.homepage", "http://localhost:$PORT/");
user_pref("toolkit.legacyUserProfileCustomizations.stylesheets", true);
user_pref("media.autoplay.default", 5);
user_pref("gfx.webrender.software", true);
user_pref("layers.acceleration.disabled", true);
user_pref("browser.sessionstore.max_resumed_crashes", 0);
user_pref("browser.sessionstore.max_tabs_undo", 0);
user_pref("browser.sessionstore.max_windows_undo", 0);
EOF
# no toolbars or tabs: the page is the whole window
cat > $P/chrome/userChrome.css <<'EOF'
#TabsToolbar, #nav-bar, #PersonalToolbar, #titlebar, #sidebar-box, #statuspanel { visibility: collapse !important; }
EOF

# openbox: the dashboard window sits below everything, undecorated, maximized, on every desktop
RC=~/.config/openbox/lxde-rc.xml
if [ -f $RC ] && ! grep -q 'class="beerunner"' $RC; then
  cp $RC $RC.before_beerunner
  python3 - "$RC" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
rule = """<application class="beerunner">
  <decor>no</decor>
  <focus>no</focus>
  <skip_pager>yes</skip_pager>
  <skip_taskbar>yes</skip_taskbar>
  <desktop>all</desktop>
  <layer>below</layer>
  <maximized>yes</maximized>
</application>
"""
s = s.replace("<applications>\n", "<applications>\n" + rule, 1)
open(p, "w").write(s)
EOF
  openbox --reconfigure 2>/dev/null
fi

# alive PIDFILE WHAT: the pid is running AND is our loop for WHAT. A pid file left from before a reboot
# can name an unrelated process that got the same pid; trusting kill -0 alone skipped the server and
# Firefox for a whole boot (2026-12-11).
alive() { [ -f "$1" ] && local p && p=$(cat "$1") && kill -0 "$p" 2>/dev/null && tr '\0' ' ' < /proc/$p/cmdline | grep -qF -- "$2"; }
loop() {  # loop NAME COMMAND...: restart COMMAND whenever it exits, in the background
  local name=$1; shift
  alive $D/$name.pid "$2" && return  # $2: the script the command runs, e.g. $D/runner_dashboard.py
  setsid nohup bash -c 'while true; do "$@"; sleep 5; done' _ "$@" >> $D/$name.log 2>&1 < /dev/null &
  echo $! > $D/$name.pid
}
loop server python3 $D/runner_dashboard.py --port $PORT
loop guard python3 $D/browser_guard.py --keep-profile $P
sleep 2
# each launch starts clean: no "restore previous tabs" bar after a kill
cat > $D/firefox.sh <<EOF
#!/bin/bash
rm -rf "$P/sessionstore-backups" "$P/sessionstore.jsonlz4"
exec env MOZ_CRASHREPORTER_DISABLE=1 /usr/lib/firefox/firefox --profile $P --no-remote --class beerunner --name beerunner http://localhost:$PORT/
EOF
loop firefox bash $D/firefox.sh
# "show desktop" / minimize-all iconifies it too, leaving a black desktop: map it again
cat > $D/unhide.sh.new <<'EOF'
#!/bin/bash
while sleep 5; do
  for w in $(xdotool search --class beerunner 2>/dev/null); do  # skip Firefox's tiny helper windows
    xdotool getwindowname "$w" 2>/dev/null | grep -q "^Bee Runner" || continue
    xprop -id "$w" WM_STATE 2>/dev/null | grep -q Iconic && xdotool windowmap "$w"
  done
done
EOF
mv $D/unhide.sh.new $D/unhide.sh  # never rewrite a running script in place
loop unhide bash $D/unhide.sh

# the queue runner: if it is not running (e.g. after a reboot), start it paused, with the reason in
# the pause file (the dashboard shows it), so nothing resumes unattended
Q=~/runs/queue.json
if [ -f $Q ] && ! ps -eo args | grep -q "^[^ ]*python[^ ]* tools/run_queue.py --queue $Q run"; then
  MSG="$(TZ=America/Phoenix date '+%b %d %H:%M') AZ: the runner was not running at login (machine up since $(TZ=America/Phoenix date -d "@$(date -d "$(uptime -s)" +%s)" '+%b %d %H:%M') AZ), so it was started paused. Check the queue, then: rm ~/runs/queue.pause"
  if [ -f ~/runs/queue.pause ]; then echo "$MSG" >> ~/runs/queue.pause; else echo "$MSG" > ~/runs/queue.pause; fi
  (cd ~/sili_quartz_diag && setsid nohup ~/venv_quartz/bin/python tools/run_queue.py --queue $Q run >> ~/runs/queue_runner.log 2>&1 < /dev/null &)
fi

# at login from now on
AS=~/.config/lxsession/LXDE/autostart
if [ -f $AS ] && ! grep -q runner_dashboard_start $AS; then
  echo "@bash $D/runner_dashboard_start.sh" >> $AS
fi
echo "dashboard: http://$(uname -n):$PORT/  (pids in $D)"
