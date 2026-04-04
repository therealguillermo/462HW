import os
import sys
import numpy as np


# Read the input.txt as path and get the client and aps positions
def load_data(path):
    # Create a list of each row, where line.split() is another list of words in the line. 
    rows = []
    with open(path, "r") as file:
        for line in file:
            line = line.strip()
            if line == "": # Skip blank lines
                continue
            words = line.split()
            rows.append(words)

    # Create an numpy array from the list of the first row of the list
    client = np.array(rows[0], dtype=float)

    # Extract the value of N which is the number of APs
    N = int(rows[1][0])

    # Create a list (aps) of the AP positions by slicing the rows list
    first_ap_row = 2
    last_ap_row = 2 + N
    ap_position_rows = rows[first_ap_row:last_ap_row]
    aps = np.array(ap_position_rows, dtype=float)


    #print(client, aps)
    # Return our client and aps positions as np arrays
    return client, aps


# Read the AP baseband file and return an np array of complex samples
def read_ap(file):
    # List to store the complex samples
    out = []
    # Read the file line by line
    for line in file:
        line = line.strip()
        if line: # Skip blank lines
            # Replace 'i' with 'j' and append to the list
            out.append(complex(line.replace("i", "j")))
    # Return the list as a numpy array of data type complex128 (double precision complex numbers)
    return np.array(out, dtype=np.complex128)




phase_step = 1_000_000 # 1 MHz sampling rate (from pdf)
# Estimate Doppler shift for one AP from its baseband file by averaging phase increments.
def doppler_hz(file):
    with open(file) as file:
        # Extract the complex samples from the file
        x = read_ap(file)

    ## **WARNING** This is a very slow solution, probably should use numpy to solve this faster
    # Here we track total, because later we can average each phase step by dividing by n (# of samples)
    total = 0j
    for k in range(1, len(x)):
        # Here x[k] is the current sample and x[k - 1] is the previous sample
        # Multiplying them together like this gives us the difference in phase between the two sameples
        total += x[k] * np.conj(x[k - 1])

    n = len(x) - 1 # number of samples
    avg_phase_step = np.angle(total / n) # average phase step per sample (radians)

    # Here we convert radians to Hertz by doing ((avg_phase_step / 2pi) * 1MHz)
    return avg_phase_step * phase_step / (2*np.pi) 



