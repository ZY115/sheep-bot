"""Close only the finished, single-tab Terminal window of a Mac .command."""
import os
import subprocess
import sys
import uuid


CLOSE = """
on run argv
    set device to item 1 of argv
    set marker to item 2 of argv
    repeat 20 times
        delay 0.4
        if application "Terminal" is not running then return
        tell application "Terminal"
            repeat with w in windows
                try
                    set wid to id of w
                    set t to tab 1 of window id wid
                    if (tty of t) is device and not (busy of t) and (processes of t) is {} then
                        if (history of t) contains marker then
                            if (count tabs of window id wid) is 1 and (processes of t) is {} and not (busy of t) then
                                close window id wid
                                return
                            end if
                        end if
                    end if
                end try
            end repeat
        end tell
    end repeat
end run
"""


def schedule_close():
    if (sys.platform != "darwin" or os.environ.get("TERM_PROGRAM") != "Apple_Terminal"
            or not sys.stdout.isatty() or not sys.stdin.isatty()):
        return
    device = os.ttyname(1)
    if device != os.ttyname(0):
        return
    marker = "sheep-" + uuid.uuid4().hex
    print("\n" + marker, flush=True)
    # The watcher must not keep a file descriptor on the terminal. A live
    # shell, a shared window or a recycled tty without our token never matches.
    subprocess.Popen(["/usr/bin/osascript", "-e", CLOSE, device, marker],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


if __name__ == "__main__":
    schedule_close()
