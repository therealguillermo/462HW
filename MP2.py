import os
import sys
#import time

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



carrier_frequency = 5_800_000_000.0 # 5.8GHZ
speed_of_light = 299_792_458.0 # 299,792,458 m/s 
# Now it comes down to calculating the velocity, we can do this using vector math concepts from Calc 3 and doppler shift formula

# The idea in this function is we have the equation for an AP: unit_vector * velo_vector(our answer) = velo_of_client_relative_to_ap
# So we find the 4 unit vectors, and the 4 right-hand-sides (velo_of_client_relative_to_ap) 
# and we use those 4 equations to solve for our 3 unknowns being the 3 components of the velo_vector

def calculate_velocity(client, aps, dopplers):
    # Here we get a numpy array of the direction vectors from the APs to the client
    direction_vectors = client - aps

    # Here we get a numpy array of the distances (lengths) of the direction vectors
    # this funciton basically just does sqrt(x^2 + y^2 + z^2) so vector length from calc 3
    # and axis=1 means x, y, z pairs exist along each row
    distances = np.linalg.norm(direction_vectors, axis=1)
    
    # We then get the unit vectors by dividing the direction vectors by their distances
    # since distances=[dist1, dist2, dist3, distn] we have to reformat the array for division to get unit vectors 
    # distances[:, None]=[[dist1], [dist2], [dist3], [distn]]
    unit_vectors = direction_vectors / distances[:, None]

    # Here we rearrange the Doppler equation to get the velocity component toward each AP. 
    # Since the AP is stationary (v_source=0), the equation simplifies to:
    # v_toward_ap = -(c/fc) * fd, where fd is the measured Doppler shift in Hz
    rhs = -(speed_of_light / carrier_frequency) * dopplers

    # Here we have 4 equations and 3 unknowns, so we use the least squares method to solve for the best fit velocity vector
    v, _, _, _ = np.linalg.lstsq(unit_vectors, rhs, rcond=None)

    return v

def main():
    inp = sys.argv[1] # input path
    client, aps = load_data(inp) # load data from the given path
    folder = os.path.dirname(inp) or "." # get the folder of the input file

    N = len(aps)
    ap_baseband_paths = [
        os.path.join(folder, f"AP{k}.txt") for k in range(1, N + 1) # AP1.txt, AP2.txt, ... APN.txt
    ]
    doppler_hz_per_ap = [doppler_hz(path) for path in ap_baseband_paths]
    
    dopplers = np.array(doppler_hz_per_ap)

    v = calculate_velocity(client, aps, dopplers) # calculate the velocity
    print("%.6f %.6f %.6f" % (v[0], v[1], v[2])) # print the velocity


if __name__ == "__main__":
    #start_time = time.perf_counter()
    
    main()

    #elapsed = time.perf_counter() - start_time
    #print("runtime: %.3f s" % elapsed, file=sys.stderr)