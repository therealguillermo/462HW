import os
import sys
import numpy as np



def load_data(path):
    # Read the file line by line. Skip blank lines. Each non-blank line becomes a list of words.
    rows = []
    with open(path, "r") as file:
        for line in file:
            line = line.strip()
            if line == "":
                continue
            words = line.split()
            rows.append(words)

    # Line 1: client position as three numbers (x, y, z) in meters.
    client = np.array(rows[0], dtype=float)

    # Line 2: first number on that line is how many access points (APs) there are.
    number_of_aps = int(rows[1][0])

    # Lines 3 onward: one line per AP, each with (x, y, z).
    first_ap_row = 2
    last_ap_row = 2 + number_of_aps
    ap_position_rows = rows[first_ap_row:last_ap_row]
    aps = np.array(ap_position_rows, dtype=float)

    print(client, aps)
    return client, aps



def read_ap(file):
    out = []
    for _ in range(CHUNK):
        line = file.readline()
        if not line:
            break
        line = line.strip()
        if line:
            # complex("a+bj") builds a + b*j; explicit dtype keeps double-precision complex storage.
            out.append(complex(line.replace("i", "j")))
    return np.array(out, dtype=np.complex128)
