# Numpy gives us fast arrays, linear algebra (norms, least squares), and complex math
# (conjugate, angle) which we use for Doppler and velocity estimation.
import os
import sys

import numpy as np

# Carrier frequency fc in Hz (5.8 GHz band — used in the Doppler–velocity relation).
FC = 5.8e9
# Sampling rate fs in Hz: phase difference between adjacent samples maps to Doppler via fs.
FS = 1e6
# Speed of light c (m/s); appears in v·û = -(c/fc) * f_d for line-of-sight unit vector û.
C = 299792458.0
# How many complex baseband samples to read at once from each AP file (memory vs. I/O tradeoff).
CHUNK = 200000


#######
# Receiver-side processing for the MP: read geometry and AP baseband files, estimate Doppler per AP,
# then solve for the client's 3D velocity with numpy (phase differences, conjugates, lstsq).
#######


# Load geometry from input.txt: first line is client (x,y,z), second line is AP count,
# following lines are each AP's 3D position. We parse into float numpy arrays for vector math.
def load_positions(path):
    # Split each non-empty line on whitespace into a list of strings.
    rows = [ln.split() for ln in open(path) if ln.split()]
    # First row: three coordinates for the client position in meters.
    client = np.array(rows[0], dtype=float)
    # Second row's first token: how many access points follow.
    n = int(rows[1][0])
    # Next n rows: each row is one AP's (x, y, z). Shape becomes (n, 3) for broadcasting with client.
    aps = np.array(rows[2 : 2 + n], dtype=float)
    return client, aps


# Read up to CHUNK lines from an already-open file; each line is one complex sample as text.
# Python's complex() understands 'j' but not 'i', so we swap the imaginary suffix.
def read_samples(f):
    out = []
    for _ in range(CHUNK):
        line = f.readline()
        if not line:
            break
        line = line.strip()
        if line:
            # complex("a+bj") builds a + b*j; explicit dtype keeps double-precision complex storage.
            out.append(complex(line.replace("i", "j")))
    return np.array(out, dtype=np.complex128)


# Estimate Doppler shift (Hz) for one AP from its baseband file by averaging phase increments.
# For sample x[n], x[n]*conj(x[n-1]) has angle ≈ 2π * f_d / f_s (small-angle / wrapped phase assumption).
# Mean angle of those products → one step; then f_d = (Δφ * f_s) / (2π).
def doppler_hz(path):
    total = 0j
    n = 0
    prev = None
    f = open(path)
    while True:
        x = read_samples(f)
        if len(x) == 0:
            break
        # Bridge chunk boundary: correlate first sample of this chunk with last of previous chunk.
        if prev is not None:
            total += x[0] * np.conj(prev)
            n += 1
        # Within chunk: sum x[k]*conj(x[k-1]) for k = 1..len-1 (vectorized).
        if len(x) > 1:
            total += np.sum(x[1:] * np.conj(x[:-1]))
            n += len(x) - 1
        prev = x[-1]
    f.close()
    # np.angle returns principal value in (-π, π]; average phase step per sample (radians).
    step = np.angle(total / n)
    # Convert radians/sample at rate FS to cyclic frequency in Hz.
    return step * FS / (2 * np.pi)


# Given client position, AP positions, and Doppler estimate per AP, solve for 3D velocity v = (vx,vy,vz).
# Line-of-sight from client to AP i: vector l_i = client - ap_i, distance r_i = ||l_i||, unit vector u_i = l_i/r_i.
# Doppler relation: u_i · v = -(c/fc) * f_{d,i}  →  stack rows u_i into matrix U, solve U v = rhs in least-squares sense.
def velocity(client, aps, fd):
    # For each AP, los is the 3D vector from that AP to the client (client position minus AP position).
    los = client - aps
    # Euclidean length per row: shape (n,) so we can normalize each 3D vector to unit length.
    r = np.linalg.norm(los, axis=1)
    # Unit vectors û_i along line of sight (column-wise divide: each row divided by its scalar r_i).
    u = los / r[:, None]
    # Right-hand side: -(c/fc) * f_d for each AP — one scalar equation per row in the least-squares system.
    rhs = -(C / FC) * fd
    # lstsq finds v minimizing ||U v - rhs||_2 when n ≥ 3 (overdetermined) or best fit if rank-deficient.
    v, _, _, _ = np.linalg.lstsq(u, rhs, rcond=None)
    return v


# Entry point: read input path from argv, load positions, compute Doppler per AP file, then velocity; print vx vy vz.
def main():
    inp = sys.argv[1]
    # Directory containing input.txt and AP1.txt, AP2.txt, ... (same folder as the input file).
    folder = os.path.dirname(inp) or "."
    client, aps = load_positions(inp)
    # One Doppler estimate per AP: AP1.txt, AP2.txt, ... in the same folder as input.txt.
    fd = np.array(
        [doppler_hz(os.path.join(folder, "AP%d.txt" % k)) for k in range(1, len(aps) + 1)]
    )
    v = velocity(client, aps, fd)
    # Assignment-style output: three floats with six digits after the decimal.
    print("%.6f %.6f %.6f" % (v[0], v[1], v[2]))


if __name__ == "__main__":
    main()
