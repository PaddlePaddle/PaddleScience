# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import hashlib
import os
import os.path as osp
import shutil
import tarfile
import time
import zipfile

import requests
import tqdm

from ppsci.utils import logger
from ppsci.utils import misc

__all__ = ["get_weights_path_from_url"]

WEIGHTS_HOME = osp.expanduser("~/.paddlesci/weights")

DOWNLOAD_RETRY_LIMIT = 3


def is_url(path):
    """
    Whether path is URL.

    Args:
        path (str): URL string or not.
    """
    return path.startswith("http://") or path.startswith("https://")


def get_weights_path_from_url(url, md5sum=None):
    """Get weights path from WEIGHT_HOME, if not exists,
    download it from url.

    Args:
        url (str): Download url
        md5sum (str): md5 sum of download package

    Returns:
        str: a local path to save downloaded weights.
    """
    path = get_path_from_url(url, WEIGHTS_HOME, md5sum)
    return path


def _map_path(url, root_dir):
    # parse path after download under root_dir
    fname = osp.split(url)[-1]
    fpath = fname
    return osp.join(root_dir, fpath)


def get_path_from_url(url, root_dir, md5sum=None, check_exist=True, decompress=True):
    """Download from given url to root_dir.
    if file or directory specified by url is exists under
    root_dir, return the path directly, otherwise download
    from url and decompress it, return the path.

    Args:
        url (str): Download url
        root_dir (str): Root dir for downloading, it should be
                        WEIGHTS_HOME or DATASET_HOME
        md5sum (str): md5 sum of download package
        check_exist (bool): Whether to skip download if file exists and matches md5. Defaults to True.
        decompress (bool): Whether to decompress tar/zip files after download. Defaults to True.

    Returns:
        str: a local path to save downloaded models & weights & datasets.
    """
    if not is_url(url):
        raise ValueError(f"Given url({url}) is not valid")
    # parse path after download to decompress under root_dir
    fullpath = _map_path(url, root_dir)
    # Mainly used to solve the problem of downloading data from different
    # machines in the case of multiple machines. Different nodes will download
    # data, and the same node will only download data once.
    rank_id_curr_node = int(os.environ.get("PADDLE_RANK_IN_NODE", 0))

    # Keep cache check inside RankZeroOnly so all ranks hit the same dist.barrier()
    # even when nodes have differing local cache states.
    with misc.RankZeroOnly(rank_id_curr_node) as is_master:
        if is_master:
            if osp.exists(fullpath) and check_exist and _md5check(fullpath, md5sum):
                logger.message(
                    f"Found {fullpath} already in {root_dir}, skip downloading."
                )
            else:
                fullpath = _download(url, root_dir, md5sum, check_exist=check_exist)

    if decompress and (tarfile.is_tarfile(fullpath) or zipfile.is_zipfile(fullpath)):
        with misc.RankZeroOnly(rank_id_curr_node) as is_master:
            if is_master:
                fullpath = _decompress(fullpath)
        if not is_master:
            fullpath = _get_decompressed_path(fullpath)

    return fullpath


def _download(url, path, md5sum=None, check_exist=True):
    """
    Download from url, save to path.

    url (str): Download url
    path (str): Download to given path
    """
    if not osp.exists(path):
        os.makedirs(path)

    fname = osp.split(url)[-1]
    fullname = osp.join(path, fname)
    retry_cnt = 0

    while (not check_exist and retry_cnt == 0) or not (
        osp.exists(fullname) and _md5check(fullname, md5sum)
    ):
        if retry_cnt < DOWNLOAD_RETRY_LIMIT:
            retry_cnt += 1
        else:
            raise RuntimeError(f"Download from {url} failed. " "Retry limit reached")

        logger.message(f"Downloading {fname} from {url}")

        try:
            req = requests.get(url, stream=True)
        except Exception as e:  # requests.exceptions.ConnectionError
            logger.warning(
                f"Downloading {fname} from {url} failed {retry_cnt + 1} times with exception {str(e)}"
            )
            time.sleep(1)
            continue

        with req:
            if req.status_code != 200:
                raise RuntimeError(
                    f"Downloading from {url} failed with code " f"{req.status_code}!"
                )

            # For protecting download interrupted, download to
            # tmp_fullname firstly, move tmp_fullname to fullname
            # after download finished
            tmp_fullname = fullname + "_tmp"
            total_size = req.headers.get("content-length")
            with open(tmp_fullname, "wb") as f:
                if total_size:
                    with tqdm.tqdm(total=(int(total_size) + 1023) // 1024) as pbar:
                        for chunk in req.iter_content(chunk_size=1024):
                            f.write(chunk)
                            pbar.update(1)
                else:
                    for chunk in req.iter_content(chunk_size=1024):
                        if chunk:
                            f.write(chunk)
        shutil.move(tmp_fullname, fullname)
        logger.message(f"Finish downloading pretrained model and saved to {fullname}")

    return fullname


def _md5check(fullname, md5sum=None):
    if md5sum is None:
        return True

    logger.message(f"File {fullname} md5 checking...")
    md5 = hashlib.md5()
    with open(fullname, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            md5.update(chunk)
    calc_md5sum = md5.hexdigest()

    if calc_md5sum != md5sum:
        logger.error(
            f"File {fullname} md5 check failed, {calc_md5sum}(calc) != "
            f"{md5sum}(base)"
        )
        return False
    return True


def _decompress(fname):
    """
    Decompress for zip and tar file
    """
    logger.message(f"Decompressing {fname}...")

    # For protecting decompressing interrupted,
    # decompress to fpath_tmp directory firstly, if decompress
    # succeed, move decompress files to fpath and delete
    # fpath_tmp and remove download compress file.

    if tarfile.is_tarfile(fname):
        uncompressed_path = _uncompress_file_tar(fname)
    elif zipfile.is_zipfile(fname):
        uncompressed_path = _uncompress_file_zip(fname)
    else:
        raise TypeError(f"Unsupported compress file type {fname}")

    return uncompressed_path


def _get_uncompressed_path(filepath, file_list):
    file_dir = os.path.dirname(filepath)
    if _is_a_single_file(file_list):
        rootpath = file_list[0]
    elif _is_a_single_dir(file_list):
        rootpath = file_list[0].replace("\\", "/").split("/")[0]
    else:
        rootpath = os.path.splitext(filepath)[0].split(os.sep)[-1]
    return os.path.join(file_dir, rootpath)


def _get_decompressed_path(fname):
    if tarfile.is_tarfile(fname):
        with tarfile.open(fname, "r:*") as files:
            file_list = files.getnames()
    elif zipfile.is_zipfile(fname):
        with zipfile.ZipFile(fname, "r") as files:
            file_list = files.namelist()
    else:
        raise TypeError(f"Unsupported compress file type {fname}")
    return _get_uncompressed_path(fname, file_list)


def _uncompress_file_zip(filepath):
    with zipfile.ZipFile(filepath, "r") as files:
        file_list = files.namelist()
        file_dir = os.path.dirname(filepath)
        uncompressed_path = _get_uncompressed_path(filepath, file_list)

        if _is_a_single_file(file_list) or _is_a_single_dir(file_list):
            extract_dir = file_dir
        else:
            extract_dir = uncompressed_path
            if not os.path.exists(extract_dir):
                os.makedirs(extract_dir)
        for item in file_list:
            files.extract(item, extract_dir)

    return uncompressed_path


def _uncompress_file_tar(filepath, mode="r:*"):
    with tarfile.open(filepath, mode) as files:
        members = files.getmembers()
        file_list = [m.name for m in members]
        file_dir = os.path.dirname(filepath)
        uncompressed_path = _get_uncompressed_path(filepath, file_list)

        if _is_a_single_file(file_list) or _is_a_single_dir(file_list):
            extract_dir = file_dir or "."
        else:
            extract_dir = uncompressed_path

        # Validate every member before writing anything to disk.
        for member in members:
            tarfile.data_filter(member, extract_dir)

        if not os.path.exists(extract_dir):
            os.makedirs(extract_dir)

        for member in members:
            files.extract(member, extract_dir, filter="data")

    return uncompressed_path


def _is_a_single_file(file_list):
    if len(file_list) == 1 and os.sep not in file_list[0] and "/" not in file_list[0]:
        return True
    return False


def _is_a_single_dir(file_list):
    if not file_list:
        return False
    new_file_list = []
    for file_path in file_list:
        if "/" in file_path:
            file_path = file_path.replace("/", os.sep)
        elif "\\" in file_path:
            file_path = file_path.replace("\\", os.sep)
        new_file_list.append(file_path)

    file_name = new_file_list[0].split(os.sep)[0]
    for i in range(1, len(new_file_list)):
        if file_name != new_file_list[i].split(os.sep)[0]:
            return False
    return True
