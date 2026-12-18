#!/usr/bin/env python3
"""Log board input power at 10 Hz from the INA3221 sensor: t (time.time()), mV, mA, mW.

    python3 power_logger.py volt.csv

Every sample is flushed, so a power cut loses nothing.
"""
import glob
import sys
import time

nodes = sorted(glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*"))   # the index changes across reboots
if not nodes:
    sys.exit("no INA3221 power sensor found: is this a Jetson?")
with open(sys.argv[1], "w", buffering=1) as out:
    out.write("t,mV,mA,mW\n")
    while True:
        try:
            mv, ma = (int(open(f"{nodes[0]}/{n}").read()) for n in ("in1_input", "curr1_input"))
        except (OSError, ValueError):
            mv = ma = -1
        out.write("%.3f,%d,%d,%d\n" % (time.time(), mv, ma, mv * ma // 1000))
        time.sleep(0.1)
