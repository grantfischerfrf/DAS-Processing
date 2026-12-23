import numpy as np
from datetime import datetime, timezone, timedelta
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
import re
import os
import json
import glob
import h5py
import scipy
from scipy.signal import welch
from scipy.interpolate import interp1d
from tqdm import tqdm
from config import DASConfig



def sequence_number(path):
    filename = os.path.basename(path) #pull filename

    #downsampled format
    match = re.search(r'(\d{4}\D+\d{2}\D+\d{2}\D+\d{2}\D+\d{2}\D+\d{2})', filename) #looks for a string of dates - regex. '\D+' matches any character
    if match:
        timestamp = re.sub(r'\D+', '', match.group())
        return datetime.strptime(timestamp, "%Y%m%d%H%M%S")
        # return datetime.strptime(match.group(1), "%Y-%m-%d_%H.%M.%S")

    #old raw format
    match = re.search(r'_(\d+)\.h5$', filename) #looks for a string of the form "_<number>.h5" at the end of the filename
    if match:
        return int(match.group(1)) #return the number as an integer

    # search for a number anywhere in the filepath, return that
    match = re.search(r'\d+', path)
    if match:
        return int(match.group(0)) #returns the first match in the group

    raise ValueError(f"Filename format not recognized: {filename}")


def wavenumber(h, T, tol=1e-6, max_iter=50):
    """
    Solve the linear dispersion relation exactly via Newton-Raphson.
    h: water depth (scalar)
    T: wave period(s), scalar or array
    Returns k with same shape as T.
    """
    #newton-raphson formula is: xn+1 = xn - f(xn)/f'(xn)
    g = 9.81
    h = np.asarray(h, dtype=float) # ensure h is a float array
    sigma = 2 * np.pi / np.asarray(T, dtype=float) # ensure T is a float array and convert to angular frequency
    scalar_out = (h.ndim == 0) and (sigma.ndim == 0) # if both h and T are scalars, return a scalar k
    h = np.where(h > 0, h, np.nan) # avoid negative depths set to NaN
    k = np.broadcast_to(sigma**2 / g, np.broadcast(sigma, h).shape).copy() # initial guess for k based on deep water approximation

    for _ in range(max_iter):
        kh = k * h  # dimensionless relative depth (wavenumber x depth)
        tanh_kh = np.tanh(kh)  # tanh(kh)
        f = g * k * tanh_kh - sigma ** 2  # residual: f(k) = g*k*tanh(kh) - omega^2, should be zero at the true root
        fp = g * tanh_kh + g * kh * (1 - tanh_kh ** 2)  # f'(k): derivative of f w.r.t. k (product rule + chain rule on tanh(kh))
        dk = f / fp  # Newton-Raphson step size: dk = f(k) / f'(k)
        k = k - dk # update k toward the root: k_new = k_old - dk
        if np.max(np.abs(dk)) < tol:
            break

    return float(k) if scalar_out else k


def read_Json(filepath):

    def print_json(obj, indent=0):
        prefix = "    " * indent  #resursively read all data in the json file

        if isinstance(obj, dict):  #if the object is a dictionary, iterate through its key-value pairs
            for key, value in obj.items():  #get the key value pair
                if isinstance(value, (dict, list)): #if the value is a dictionary or a list, recursively call print_json with increased indentation
                    print(f"{prefix}{key}:")
                    print_json(value, indent + 1)
                else:
                    print(f"{prefix}{key}: {value}")

        elif isinstance(obj, list):  #if the object is a list
            for i, item in enumerate(obj):  #get the index and item in the list
                if isinstance(item, (dict, list)):  #if the item is a dictionary or a list, recursively call print_json with increased indentation
                    print(f"{prefix}[{i}]")
                    print_json(item, indent + 1)
                else:
                    print(f"{prefix}[{i}]: {item}")

    with open(filepath, 'r') as f:  #open input file
        data = json.load(f)  #load data

    print_json(data)  #print


def clip_by_time(file_paths, start_time: datetime, end_time: datetime):
    # clip the number of files that are present based on a starting and ending stime

    clipped_file_paths = [
        f for f in file_paths
        if start_time <= sequence_number(f) <= end_time
    ]
    return clipped_file_paths


def chunk_list(lst, n):
    """Split a list into n roughly equal contiguous chunks."""
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n)]


def time2dateTime(time_array):

    #convert array of unix timestamps to datetime objects
    if not isinstance(time_array, np.ndarray):
        dateTime_array = datetime.fromtimestamp(time_array, tz=timezone.utc)

    else:
        dateTime_array = np.array([datetime.fromtimestamp(t, tz=timezone.utc) for t in time_array])

    return dateTime_array


def read_dasFile(file_path:str):

    data_vars = {}
    with h5py.File(file_path) as f:

        # keys = list(f.keys()) #list all keys

        if "Acquisition" in f:
            raw = f['Acquisition']['Raw[0]']  #headers in h5 structure

        else:
            raw = f  #already decimated files without the header

        #read through each key and save as a variable to the dictionary
        for key in raw.keys():
            data_vars[key] = np.array(raw[key])

    return data_vars


def inspect_hdf5_metadata(h5_file_path):
    # This code opens an hdf5 file and lists out its contents
    # f.visititems iterates through every object in the hdf5 file recursively and applies the helper function to it
    # An object in an hdf5 file can either be a Dataset or a Group
    # A Dataset holds the raw data - like an array. It has the shape, dtype, and attributes of the array under obj.attrs
    # A Group is a folder which can contain Datasets or other nested subgroups - this creates the hierarchical structure that defines an hdf5 file
    # Groups and subgroups can have attributes as well

    with h5py.File(h5_file_path, "r") as f:

        def inspect(name, obj):
            print(f"\nPath: /{name}")
            print(f"Type: {type(obj).__name__}")

            # Print attributes attached to this object
            for key, value in obj.attrs.items():
                print(f"    ATTRIBUTE: {key} = {value}")

            # If the object is a dataset, print its dimensions and data type
            if isinstance(obj, h5py.Dataset):
                print(f"    Shape: {obj.shape}")
                print(f"    Data type: {obj.dtype}")

        # Inspect the root-level attributes
        print("ROOT ATTRIBUTES:")
        for key, value in f.attrs.items():
            print(f"    {key} = {value}")

        # Visit every group and dataset recursively using the above function
        f.visititems(inspect)


def print_all_attributes(name, obj):
    if obj.attrs:
        print(f"\nAttributes for [{name}]:")
        for key, value in obj.attrs.items():
            print(f"  {key}: {value}")


def load_processedData(processed_data_path):

    with h5py.File(processed_data_path, 'r') as f:  #open hdf5 file and read the strain and time datasets
        if 'strain' not in f:  #new files from recent das collect #TODO: find better function for parsing this
            signal = f['signal'][:]
        else:
            signal = f['strain'][:]  # shape (time, N_channels)

        time = f['time'][:]  # shape (time,)

    return signal, time


def phase2strain(phase_shifts, gauge_length=1.6):
    #use equations from Hartog 2017. Use linear theory to convert phase shifts to axial strain (Exx(t, x))
    L = 1550e-9  #wavelength of light in meters
    psi = 0.79  #pockel's coefficient for single mode glass fiber   #FIXME: This is outdated. keep things in phase shifts in the future
    nc = 1.46  #index of refraction for the optical fiber

    # strain = (L / (4 * np.pi * nc * gauge_length * psi)) * phase_shifts
    coeff = np.float32(L / (4 * np.pi * nc * gauge_length * psi)) #cut to float32 to save memory
    phase_shifts *= coeff  #multiply in place to avoid the creation of a second large array

    return phase_shifts


def strain2phase(strain, gauge_length=1.6):
    #invert the phase2strain function to convert strain back to phase shifts
    L = 1550e-9  #wavelength of light in meters
    psi = 0.79  #pockel's coefficient for single mode glass fiber
    nc = 1.46  #index of refraction for the optical fiber

    coeff = np.float32(((4 * np.pi) * nc * gauge_length * psi) / L)  #cut to float32 to save memory
    strain *= coeff  #multiply in place to avoid the creation of a second large array

    return strain


def get_DAS_PSD(file_path, nperseg=256, noverlap=None, sampling_frequency=2):

    #read file
    strain, time = load_processedData(file_path)

    #convert strain to phase - original strain to phase equation is not suitable for this calibration
    phase = strain2phase(strain)

    if noverlap is None:
        noverlap = nperseg // 2

    freqs, PSD = welch(phase, fs=sampling_frequency, nperseg=nperseg, noverlap=noverlap, axis=0) #compute PSD for each channel, returns PSD of shape (n_freqs, n_channels)

    return freqs, PSD


def get_DAS_PSD_burst(file_list, nperseg=256, sampling_frequency=2):
    """
    Concatenate raw DAS strain data across all files in a burst,
    then compute a single Welch PSD over the full burst -- matches
    how the AWAC's own 35-min burst PSD is computed.
    """
    raw_phase = []
    for f in file_list:
        strain, time = load_processedData(f)
        phase = strain2phase(strain) #convert strain back to phase - strain transfer function not applicable for this cable
        raw_phase.append(phase)

    raw_concat = np.concatenate(raw_phase, axis=0)  # concatenate along the time axis
    freqs, PSD = welch(raw_concat, fs=sampling_frequency, nperseg=nperseg, axis=0)
    return freqs, PSD


def get_AWAC_data(file_path):

    # 300m cross-shore location
    data_300 = xr.open_dataset(file_path)
    # print(list(data_300.keys())) #list all data variables, each variable should have a time array attached to it

    dirspec = data_300['directionalWaveEnergyDensity']  # sea surface wave directional energy spectrum
    # PorAST = data_300['PorAST'].values #PUV or SUV mode
    gaugeDepth = data_300['gaugeDepth']  # depth from the water surface to the top of the gauge - using pressure
    gaugeElevation = data_300['gaugeElevation']  # gauge vertical position in NAVD88
    bottomElevation = data_300['bottomEelevation']  # bottom vertical location from NAVD88 from altimiter

    # correct for DAS data using spectral matching
    S_f_theta_eta = dirspec.values  # PSD S_eta(N_samples, f, theta)
    freqs = dirspec.coords['waveFrequency'].values  # frequency bins - 0.04 - 0.4975 Hz
    dirs = dirspec.coords['waveDirectionBins'].values  # direction bins - 0 - 355
    time = dirspec.coords['time'].values  # 719 time steps over the entire month collect - one 34 minute burst per hour
    dtheta = np.gradient(dirs)[0]  # bin width in degrees - 5
    df = np.gradient(freqs)  # frequency bin widths
    T = 1 / freqs  # wave period at each frequency

    return S_f_theta_eta, freqs, dirs, time, dtheta, df, T, gaugeDepth, gaugeElevation, bottomElevation


def get_burst_files(all_paths, start_time, burst_duration_min=35):
    """Pull all files whose timestamp falls within [start_time, start_time + burst_duration) """
    burst_end = start_time + timedelta(minutes=burst_duration_min)
    burst_files = [
        f for f in all_paths
        if start_time <= sequence_number(f) < burst_end
    ]
    return sorted(burst_files, key=sequence_number)


def get_orientation(channel):
    if channel >= 500 and channel <= 1092:
        orientation = 'alongshore'
    else:
        orientation = 'cross_shore'

    return orientation


def compute_bulk_statistics(frequency_spectrum, direction_spectrum, frequency_bins, direction_bins, frequency_band=None, axis=-1):
    #compute significant wave height, peak period, and peak direction from the 1D spectrums
    if frequency_spectrum.ndim > 2:
        raise ValueError("Frequency Spectrum must be 1D or 2D array. (N_time, N_freqs) or (N_freqs)")

    if frequency_band is not None:
        Hs = 4 * np.sqrt(integrate_spectrum(frequency_spectrum[:, frequency_band], frequency_bins[frequency_band], axis=axis, integrate_over='frequency')) #significant wave height
    else:
        Hs = 4 * np.sqrt(integrate_spectrum(frequency_spectrum, frequency_bins, axis=axis, integrate_over='frequency')) #significant wave height

    if direction_spectrum is not None:
        Thetap = direction_bins[np.argmax(direction_spectrum, axis=axis)]  # peak direction bin
    else:
        Thetap = None

    if frequency_spectrum is not None:
         Tp = 1 / frequency_bins[np.argmax(frequency_spectrum, axis=axis)] #peak period bin
    else:
        Tp = None

    return Hs, Tp, Thetap


def smooth_1D_spectrum(spectrum_1D, window=5, filter_type='boxcar', mode='wrap'):
    #smooth the 1D spectrum using a moving average filter
    # the type of filter window can be boxcar (rectangular) or gaussian
    # mode determines what type of spectrum to use: wrap for 1d direction, reflect is normal for 1d frequency
    # smoothing should preserve the spectral area - integrated quantities like Hs should not be effected

    if filter_type == 'boxcar':
        from scipy.ndimage import uniform_filter1d
        return uniform_filter1d(spectrum_1D, size=window, axis=-1, mode=mode)

    if filter_type == 'gaussian':
        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(spectrum_1D, sigma=1.5, axis=-1, mode=mode)

    if filter_type not in ('boxcar' or 'gaussian'):
        raise ValueError("Invalid smoothing type. Choose 'boxcar' or 'gaussian'.")

def smooth_2D_spectrum(spectrum_2D, dir_smooth=2, freq_smooth=1):
    '''smooth a 2D directional spectrum of shape (n_freqs, n_dirs)'''
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(spectrum_2D, sigma=(freq_smooth, dir_smooth), mode=('nearest', 'wrap'))


def integrate_spectrum(spectrum, bins, axis, integrate_over):
    #integrate over a 2D spectrum along a given axis (frequency or direction) to get a 1D spectrum
    #if integrating over the directional bins, make sure to use np.nansum definition of integration instead of np.trapezoid

    if integrate_over == 'direction':
        db = np.gradient(bins)
        return np.nansum(spectrum * db, axis=axis) #FIXME: if direction bins are not uniform this will cause edge effects at the 0-355 boundary - maybe future problem

    if integrate_over == 'frequency':
        return np.trapezoid(spectrum, bins, axis=axis)

    if integrate_over not in ('frequency', 'direction'):
        raise ValueError(f"Invalid integrate_over: {integrate_over!r}. Choose 'frequency' or 'direction'.")


def rebin_psd(f_src, S_src, f_tgt):
    """Conservative rebin of a PSD onto target bins centered at f_tgt.
    Bin edges are midpoints between target centers (outer edges extended by half a bin).
    Returns the mean PSD over each target bin, so the area is conserved."""

    # spacing between neighbouring target bin centers
    d = np.diff(f_tgt)

    # target bin edges: midpoints between neighbouring centers, with the first and last
    # edge extended outward by half a bin so that every center has a lower and upper edge
    # (len(edges) = len(f_tgt) + 1)
    edges = np.concatenate(([f_tgt[0] - d[0] / 2],
                            (f_tgt[:-1] + f_tgt[1:]) / 2,  #TODO: ensure no frequency shift happens here -seems ok at first glance
                            [f_tgt[-1] + d[-1] / 2]))

    # cumulative integral of the source PSD (trapezoid), zero at f_src[0]
    # F[i] = area under the source spectrum from f_src[0] up to f_src[i]
    F = np.concatenate(([0.0], np.cumsum(0.5 * (S_src[1:] + S_src[:-1]) * np.diff(f_src))))

    # evaluate the cumulative area at the target bin edges
    # (interpolating the *integral*, not the spectrum, so partial source bins are weighted by overlap)
    F_edges = np.interp(edges, f_src, F)

    # area inside each target bin = difference of the cumulative area across its two edges;
    # dividing by the bin width converts area back to a mean PSD value (units of the original PSD)
    return np.diff(F_edges) / np.diff(edges)


def average_C_f_over_all_bursts(data_dir, save_dir):

    calib_data_paths = sorted(glob.glob(os.path.join(data_dir, '*.npz')), key=sequence_number)  # list of all calibration coefficient files in the directory

    c_all = []  # empty array for calibration coefficients
    tqdm.write('Loading Calibration Coefficients...')
    for path in tqdm(calib_data_paths, colour='yellow'):

        data = np.load(path, allow_pickle=True)  # load data
        if 'arr_0' in data:
            data = data['arr_0'].item() #go through first header

        c = data['calibration_coefficient_freq_dependent']  # pull only the frequency dependent calibration coefficient

        c_all.append(c)  # append to list

    c_all = np.stack(c_all)  # shape (n_bursts, n_channels, n_freqs)

    C_avg = np.nanmedian(c_all, axis=0)  # take the temporal median of the frequency dependent calibration coefficient

    np.save(os.path.join(save_dir, 'avg_calibCoeff_freqDependent.npy'), C_avg)  # save data

def average_C_f_over_day(data_dir, save_dir):

    #average C_f over one day
    calib_data_paths = sorted(glob.glob(os.path.join(data_dir, '*.npz')), key=sequence_number) # list of all calibration coefficient files in the directory - sorted by time
    c_day = [] #empty list for calibration coefficients
    prev_day = None #placeholder day to track when day changes
    for path in tqdm(calib_data_paths, colour='yellow'):

        timestamp = sequence_number(path) #pull the timestamp from the file
        day = timestamp.day  #pull the day that each timestamp corresponds to

        if prev_day == None:
            prev_day = day  #if the placeholder is None, populate it

        data = np.load(path, allow_pickle=True)

        if 'arr_0' in data:
            data = data['arr_0'].item() #go through first header

        c = data['calibration_coefficient_freq_dependent'] #calibration coefficient

        if prev_day == day:
            c_day.append(c) #if the placeholder == current day append to the list

        elif prev_day != day:
            c_day_stack = np.stack(c_day) #shape (n_bursts, n_channels, n_freqs)
            C_avg = np.nanmedian(c_day_stack, axis=0) #take the temporal median of the frequency dependent calibration coefficients - should only be over one day.
            np.save(os.path.join(save_dir, f'avg_calibCoeff_day_{prev_day}_freqDependent.npy'), C_avg) #save the data

            c_day.clear() #clear the list for new data
            prev_day = day #if the placeholder is set to another day, replace it

    #save the final day
    c_day_stack = np.stack(c_day)  # shape (n_bursts, n_channels, n_freqs)
    C_avg = np.nanmedian(c_day_stack, axis=0)  # take the temporal median of the frequency dependent calibration coefficients - should only be over one day.
    np.save(os.path.join(save_dir, f'avg_calibCoeff_day_{prev_day}_freqDependent.npy'), C_avg) #save the data



def ncsp2FRF(p1, p2):
    """this function converts nc StatePlane (3200 fips) to FRF coordinates
    based on kent Hathaways Code
    #
    #  15 Dec 2014
    #  Kent Hathaway.
    #  Translated from Matlab to python 2015-11-30 - Spicer Bak
    #
    #  Uses new fit (angles and scales) Bill Birkemeier determined in Nov 2014
    #
    #  This version will determine the input based on values, outputs FRF, lat/lon,
    #  and state plane coordinates.  Uses NAD83-2011.
    #
    #  IO:
    #  p1 = FRF X (m), or Longitude (deg + or -), or state plane Easting (m)
    #  p2 = FRF Y (m), or Latitude (deg), or state plane Northing (m)
    #
    #  X = FRF cross-shore (m)
    #  Y = FRF longshore (m)
    #  ALat = latitude (decimal degrees)
    #  ALon = longitude (decimal degrees, positive, or W)
    #  spN = state plane northing (m)
    #  spE = state plane easting (m)

    NAD83-86	2014
    Origin Latitude       36.1775975
    Origin Longitude      75.7496860
    m/degLat              110963.357
    m/degLon               89953.364
    GridAngle (deg)          18.1465
    Angle FRF to Lat/Lon     71.8535
    Angle FRF to State Grid  69.9747
    FRF Origin Northing  274093.1562
    Easting              901951.6805

    #  Debugging values
    p1=566.93;  p2=515.11;  % south rail at 1860
    ALat = 36.1836000
    ALon = 75.7454804
    p2= 36.18359977;
    p1=-75.74548109;
    SP:  p1 = 902307.92;
    p2 = 274771.22;

    Args:
      spE: North carolina state plane coordinate system - Easting
      spN: North carolina state plane coordinate system - Northing
      p1: first point
      p2: second point

    Returns:
      dictionary
       'xFRF': cross shore location in FRF coordinates

       'yFRF': alongshore location in FRF coodrindate system

       'StateplaneE': north carolina state plane coordinate system - easting

       'StateplaneN': north carolina state plane coordinate system - northing

    """
    r2d = 180.0 / np.pi;
    Eom = 901951.6805;  # % E Origin State Plane
    Nom = 274093.1562;  # % N Origin State Plane
    spAngle = (90 - 69.974707831) / r2d

    spE = p1
    spN = p2  # designating stateplane vars

    # to FRF coords
    spLengE = p1 - Eom
    spLengN = p2 - Nom
    R = np.sqrt(spLengE ** 2 + spLengN ** 2)
    Ang1 = np.arctan2(spLengE, spLengN)
    Ang2 = Ang1 + spAngle
    # to FRF
    X = R * np.sin(Ang2)
    Y = R * np.cos(Ang2)
    # to Lat Lon
    ans = {'xFRF': X,
           'yFRF': Y,
           'StateplaneE': spE,
           'StateplaneN': spN}
    return ans


def build_DAS_XYZ_grid():
    #FIXME: outdated function now

    # find the DAS channel closest to the awac and get the PSD to a 34 (35 for DAS) minute burst (average)

    #Number of channels
    N_channels = 1592

    #length of grid in meters
    grid_len = (N_channels * 1.6) // 2  #divide by two because the cable wraps back around on itself.

    #find where the cable lays in x FRF to match it with a depth from the larc survey.
    larc_data_path = './data/frf_awac/FRF_geomorphology_elevationTransects_survey_20260611.nc'
    larc_data = xr.open_dataset(larc_data_path)
    larc_x = larc_data.xFRF.values
    larc_y = larc_data.yFRF.values
    profile_number = larc_data.profileNumber.values
    time = larc_data.elevation.coords['time'].values
    elevation = larc_data.elevation.values  #depth profile

    #plot profile
    # plt.scatter(larc_x, larc_y, c=elevation)
    # plt.show()
    # plt.close('all')

    #pull just the bathymetry data along the yFRF=1000m transect
    cross_shore_profile_mask = (profile_number==1006)
    masked_x = larc_x[cross_shore_profile_mask]
    masked_y = larc_y[cross_shore_profile_mask]
    masked_elevation = elevation[cross_shore_profile_mask]

    #pull just the bathymetry data along the xFRF = 778
    profiles = np.unique(profile_number)

    xs = []
    ys = []
    zs = []

    for p in profiles:
        mask = profile_number == p

        idx = np.argmin(np.abs(larc_x[mask] - 778))

        xs.append(larc_x[mask][idx])
        ys.append(larc_y[mask][idx])
        zs.append(elevation[mask][idx])

    xs = np.array(xs)  #alongshore profile
    ys = np.array(ys)
    zs = np.array(zs)

    #DAS survey locations
    offshore_survey_path = './DAS_deploy/Alex_FiberLay_20250730.csv'

    offshore_survey = pd.read_csv(offshore_survey_path)
    offshore_survey_x = offshore_survey['X']
    offshore_survey_y = offshore_survey['Y']

    offshore_frf_x = []
    offshore_frf_y = []
    for x, y in zip(offshore_survey_x, offshore_survey_y):
        dict = ncsp2FRF(x, y)
        offshore_frf_x.append(dict['xFRF'])
        offshore_frf_y.append(dict['yFRF'])

    offshore_frf_x = np.array(offshore_frf_x)
    offshore_frf_y = np.array(offshore_frf_y)

    dx = np.diff(offshore_frf_x)
    dy = np.diff(offshore_frf_y)

    distance = np.sqrt(dx**2 + dy**2)

    s_survey = np.concatenate(([0], np.cumsum(distance))) #total distance along the cable in meters from the survey

    #build grid to populate - in meters
    cable_grid = np.arange(0, grid_len, 1.6)  #1.6m channel spacing
    # cable_grid = np.arange(0, s_survey.max(), 1.6)

    # interpolate outbound leg x,y from the surveyed fiber path - given a distance along the coordinate whats the x or y coordinate
    interp_x = interp1d(s_survey, offshore_frf_x, bounds_error=False)
    interp_y = interp1d(s_survey, offshore_frf_y, bounds_error=False)

    x_out = interp_x(cable_grid)
    y_out = interp_y(cable_grid)

    # mirror for the return leg to fill out N_channels
    n_return = N_channels - len(cable_grid)
    x_ret = x_out[::-1][:n_return]
    y_ret = y_out[::-1][:n_return]

    channel_x = np.concatenate([x_out, x_ret])
    channel_y = np.concatenate([y_out, y_ret])
    channel_number = np.arange(N_channels)

    # split channels by whether they're on the cross-shore or alongshore leg
    cross_shore_mask = channel_x <= 777 #xFRF location where the cable should turn
    alongshore_mask = channel_x > 777

    channel_z = np.full(N_channels, np.nan)

    # cross-shore leg: z as a function of xFRF
    sort_idx_x = np.argsort(masked_x)
    interp_z_crossshore = interp1d(masked_x[sort_idx_x], masked_elevation[sort_idx_x],
                                    bounds_error=False)
    channel_z[cross_shore_mask] = interp_z_crossshore(channel_x[cross_shore_mask])  #given an xFRF value what is the seafloor elevation here - cross-shore only

    # alongshore leg: z as a function of yFRF
    sort_idx_y = np.argsort(ys)
    interp_z_alongshore = interp1d(ys[sort_idx_y], zs[sort_idx_y],
                                    bounds_error=False)
    channel_z[alongshore_mask] = interp_z_alongshore(channel_y[alongshore_mask])  #given a yFRF value what is the seafloor elevation here - alongshore only

    channel_grid = pd.DataFrame({
        'channel': channel_number,
        'xFRF': channel_x,
        'yFRF': channel_y,
        'z': channel_z,
    })

    # save the output grid.
    # channel_grid.to_pickle('./data/frf_awac/channel_grid.pkl')

    #sanity plot
    plt.scatter(offshore_frf_x, offshore_frf_y, c='orange', s=6)
    plt.scatter(channel_grid['xFRF'], channel_grid['yFRF'], c=channel_grid['z'])
    plt.show()
    plt.close('all')


def get_channel_orientation(das_grid, half_window=2):

    '''get the orientation of the channels relative to shore normal - 71.8535 degrees relative to true North'''
    xs = das_grid['xs'] #all x coords
    ys = das_grid['ys'] # all y coords
    n = len(xs) # number of channels

    orientation = np.zeros(n) #initialize orientation array
    for ind in range(n): #loop through channel locations and indices
        if ind - half_window < 0:  #use a one-sided window if the low index is near the end of the cable
            low = 0
            high = 0 + (2 * half_window)
        elif ind + half_window > n-1: #use a one-sided window if the high index is near the end of the cable
            low = n-1 - (2 * half_window)
            high = n-1
        else:  #use half window centered on the index otherwise
            low = ind - half_window #low index of the window
            high = ind + half_window # high index of the window

        pts = np.column_stack([xs[low:high + 1], ys[low:high + 1]]) #get the points in the window
        pts = pts - pts.mean(axis=0) #center the points around the mean - shape: (half_window, 2)

        _, _, vt = np.linalg.svd(pts, full_matrices=False) #given a point cloud (pts), find the axes of the cloud.
        vx, vy = vt[0] #vt[0] is the direction along which the cloud is the longest (highest variance). This is the direction of the cable in the window. vx, vy are the x and y component vectors.
        #the line through the centroid along vt[0] minimizes the sum of squared perpendicular distances from the points to the line.
        #returns of s[0] and s[1] can be used to find window size. S[1] / S[0] will be near zero for a straight line. S is proportional to how spread out the points are along the axes.

        orientation_deg = np.degrees(np.arctan2(vy, vx)) #orientation in degrees - relative to shore normal. Positive orientation CCW from zero, negative CW from zero. To swap, add a '-' to vy
        orientation_wrapped = (orientation_deg + 90) % 180 - 90
        orientation[ind] = orientation_wrapped
    return orientation  #because


def read_mat(mat_path):
    '''Recursively print the contents of a .mat file, including nested structures and lists.
    This would likely work for more file types than just .mat - based on the hdf5 and json recursive readers,
    would need to modify file opening portion of code - though xarray does much of this for other file types already'''
    def print_mat(obj, indent=0):
        prefix = "   " * indent  #prefix before each object in the print statement - indented to show the nesting of the data structure

        if isinstance(obj, dict):  #if the object is a dictionary, iterate through its items
            for key, value in obj.items():  #pull the key value pairs

                if key.startswith('_'):  #skip keys that start with an underscore - matlab metadata
                    continue

                print(f'{prefix}{key}:')  #print the key
                print_mat(value, indent+1) # recursively call the function to print the contents of the nested structure inside the dict/list

        elif isinstance(obj, np.ndarray) and obj.dtype.names is not None:  # if the value is a matlab structure or structured array
            for name in obj.dtype.names:
                value = obj[name]  # get the value of the field
                print(f"{prefix}{name}:")  # print the name of the field
                print_mat(value, indent + 1)  # recursively call the function to print the contents of the nested structure inside the field

        elif isinstance(obj, np.ndarray): #check if the object is a numpy array

            if obj.ndim == 0: #check if the array is 0-dimensional
                value = obj.item() #extract the underlying object

                if isinstance(value, np.ndarray): #check if the object is a numpy array of numpy arrays
                    print_mat(value, indent + 1) #recursively call the function to print the contents of the nested structure inside the array
                elif isinstance(value, str): #check if the object is a string
                    print(f"{prefix}Values: {value}") #print the string value

                return

            print(f"{prefix}Type: {type(obj).__name__}") #print the type of the object
            print(f"{prefix}Shape: {obj.shape}") #print the shape of the object
            print(f"{prefix}Dtype: {obj.dtype}") #print the data type of the object

        elif isinstance(obj, (list, tuple)): # check if the object is a list or tuple
            for i, item in enumerate(obj):
                if item.startswith('_'):
                    continue
                print(f"{prefix}[{i}]:")  # print the index of the item
                print_mat(item, indent + 1)  # recursively call the function to print the contents of the nested structure inside the list/tuple

        else: #everything else
            print(f"{prefix}Type: {type(obj).__name__}")  # print the type of the object
            print(F"{prefix}Value: {obj}")  # print the value of the object


    mat_contents = scipy.io.loadmat(str(mat_path), squeeze_me=True, struct_as_record=True) #load the mat file from the path
    print_mat(mat_contents) #call the print_mat function to print all contents inside the file


def get_f_k_2D(phase, channel_start, channel_end, config, pad_factor=4):
    '''2D f-k power spectrum over a straight cable segment. Positive k = propagating toward increasing channel index (positive x points offshore).'''

    phase = phase[:, channel_start:channel_end+1]  # clip by channel location

    n_samples, n_channels = np.shape(phase)  # shape of the strain array

    dx = config.channel_spacing # channel space in m
    fs = config.decimated_sampling_frequency #sampling frequency in Hz

    win = np.hanning(n_samples)[:, None] * np.hanning(n_channels)[None, :]  # taper both axes
    phase = phase * win #apply hanning window taper

    nk = pad_factor * n_channels  # zero-pad in space only to smooth the k axis
    F = np.fft.fft(np.fft.ifft(phase, n=nk, axis=1) * nk, axis=0)  # fft in time, ifft in space -> +k = toward +channel
    P = np.abs(F) ** 2 * dx / (fs * np.sum(win ** 2))  # rad^2 / (Hz * cycles/m)
    P = P / (2 * np.pi)  # rad^2 / (Hz * rad/m)

    f = np.fft.fftfreq(n_samples, d=1 / fs)
    k = 2 * np.pi * np.fft.fftfreq(nk, d=dx)  # rad/m
    P = np.fft.fftshift(P, axes=1)
    k = np.fft.fftshift(k)

    pos = (f >= config.wave_band_min) & (f <= 0.5)  # wave band only
    return f[pos], k, P[pos, :]




if __name__ == "__main__":

    config = DASConfig()
    #
    # #read_Json Files - DAS configuration and engineering chain
    # optical_setup = './documentation/FRF_Fiber1Mode8_Fiber2Mode10_1.6mGL_opticalSetUp.json'
    # engineering_chain = './documentation/ONYX-0564 Fiber 1__SimpleLinearAssetChainFiber1_V2_v50_engineeringChain.json'
    # raw_file = os.getcwd() + '/data/raw_66/1400_UTC/decimator_2026-06-06_13.55.01_UTC_011456.h5'
    # read_Json(optical_setup)
    # #
    # #read attributes
    # with h5py.File(raw_file, 'r') as f:
    #     # First, print root attributes
    #     print_all_attributes(raw_file, f)
    #     # Then, recursively visit all objects inside the file
    #     f.visititems(print_all_attributes)

    #average frequency dependent calibration coefficient over all data bursts
    save_dir = config.data_directory / 'modeling_and_calibration/2026_09/timeAvg_freq_dependent_calib_coeff_weighted'
    os.makedirs(save_dir, exist_ok=True)  #create directory if it does not exist

    data_dir = config.data_directory / 'modeling_and_calibration/2026_09/calibration_data_burst_600_weighted'
    # c_all = average_C_f_over_all_bursts(data_dir, save_dir)
    average_C_f_over_day(data_dir, save_dir)

    #inspect metadata
    # das_file_path = config.data_directory / 'processed_66/test/decimator_2026-06-06_14.00.01_UTC_011457.h5'
    # inspect_hdf5_metadata(das_file_path)

