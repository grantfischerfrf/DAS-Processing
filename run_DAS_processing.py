import os
import glob
from tqdm import tqdm
from functools import partial
from multiprocessing import Pool
from config import DASConfig

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"   #This must happen otherwise the workers get stuck and only the last file is saved

from FRF_DAS_processing import process_worker, sequence_number


if __name__ == '__main__':

    config = DASConfig() #initialize configuration parameters

    #folders containing the data to be processed - I typically run this month by month based on when I need data, but it can easily be changed
    datafolders = glob.glob(str(config.data_directory / 'new_frf/decimated/2026/09-Sep/*'))

    #folder where the data is to be saved
    savedir = config.data_directory / 'new_frf/processed/2026/09-Sep'

    for folder in datafolders:  #loop through each folder in the directory

        savefolder = os.path.join(savedir, os.path.basename(folder)) #create folder for saving data

        os.makedirs(savefolder, exist_ok=True) #create folder if it does not exist

        all_files = sorted(glob.glob(os.path.join(folder, '*.h5')), key=sequence_number) #create a list of all files

        indices = range(1, len(all_files) - 1)  #indices to loop through - skip first file to avoid edge effects

        #DAS configuration parameters
        gauge_length = config.gauge_length #meters
        sampling_frequency = config.decimated_sampling_frequency #hertz
        temporal_window = config.temporal_window #minutes
        # downsample_frequency = config.decimated_sampling_frequency #hertz

        worker = partial(process_worker,
                         all_files=all_files, savefolder=savefolder,
                         gauge_length=gauge_length, sampling_frequency=sampling_frequency, temporal_window=temporal_window,
                         downsample=False, multi_save=True) #define a worker function for the multiprocessing

        with Pool(processes=6) as pool:  #loop through all the files and process with 'x' number of workers - if you are using multi_save=False, only one worker can be used - can't concurrent write the same file
            for msg in tqdm(pool.imap_unordered(worker, indices), total=len(indices), colour='yellow', desc=os.path.basename(folder)):  #Processes the files in an unordered manner - can return 1, 3, 2
                pass

                tqdm.write(msg) #write message when one iteration is finished



