# import os
# import json
# import numpy as np
# import torch
# from torch.utils.data import Dataset
# import PIL.Image
# try:
#     import pyspng
# except ImportError:
#     pyspng = None


# class ImgVAELabelDataset(Dataset):
#     def __init__(self, data_dir):
#         PIL.Image.init()
#         supported_ext = PIL.Image.EXTENSION.keys() | {'.npy'}

#         self.images_dir = os.path.join(data_dir, 'images')
#         self.features_dir = os.path.join(data_dir, 'vae-sd')

#         # images
#         self._image_fnames = {
#             os.path.relpath(os.path.join(root, fname), start=self.images_dir)
#             for root, _dirs, files in os.walk(self.images_dir) for fname in files
#             }
#         self.image_fnames = sorted(
#             fname for fname in self._image_fnames if self._file_ext(fname) in supported_ext
#             )
#         # features
#         self._feature_fnames = {
#             os.path.relpath(os.path.join(root, fname), start=self.features_dir)
#             for root, _dirs, files in os.walk(self.features_dir) for fname in files
#             }
#         self.feature_fnames = sorted(
#             fname for fname in self._feature_fnames if self._file_ext(fname) in supported_ext
#             )
#         # labels
#         fname = 'dataset.json'
#         with open(os.path.join(self.features_dir, fname), 'rb') as f:
#             labels = json.load(f)['labels']
#         labels = dict(labels)
#         labels = [labels[fname.replace('\\', '/')] for fname in self.feature_fnames]
#         labels = np.array(labels)
#         self.labels = labels.astype({1: np.int64, 2: np.float32}[labels.ndim])


#     def _file_ext(self, fname):
#         return os.path.splitext(fname)[1].lower()

#     def __len__(self):
#         assert len(self.image_fnames) == len(self.feature_fnames), \
#             "Number of feature files and label files should be same"
#         return len(self.feature_fnames)

#     def __getitem__(self, idx):
#         image_fname = self.image_fnames[idx]
#         feature_fname = self.feature_fnames[idx]
#         image_ext = self._file_ext(image_fname)
#         with open(os.path.join(self.images_dir, image_fname), 'rb') as f:
#             if image_ext == '.npy':
#                 image = np.load(f)
#                 image = image.reshape(-1, *image.shape[-2:])
#             elif image_ext == '.png' and pyspng is not None:
#                 image = pyspng.load(f.read())
#                 image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)
#             else:
#                 image = np.array(PIL.Image.open(f))
#                 image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)

#         features = np.load(os.path.join(self.features_dir, feature_fname))
#         return torch.from_numpy(image), torch.from_numpy(features), torch.tensor(self.labels[idx])


# class VAELabelDataset(Dataset):
#     def __init__(self, data_dir):
#         PIL.Image.init()
#         supported_ext = PIL.Image.EXTENSION.keys() | {'.npy'}
#         self.features_dir = os.path.join(data_dir, 'vae-sd')

#         self._feature_fnames = {
#             os.path.relpath(os.path.join(root, fname), start=self.features_dir)
#             for root, _dirs, files in os.walk(self.features_dir) for fname in files
#             }
#         self.feature_fnames = sorted(
#             fname for fname in self._feature_fnames if self._file_ext(fname) in supported_ext
#             )
#         # labels
#         fname = 'dataset.json'
#         with open(os.path.join(self.features_dir, fname), 'rb') as f:
#             labels = json.load(f)['labels']
#         labels = dict(labels)
#         labels = [labels[fname.replace('\\', '/')] for fname in self.feature_fnames]
#         labels = np.array(labels)
#         self.labels = labels.astype({1: np.int64, 2: np.float32}[labels.ndim])


#     def _file_ext(self, fname):
#         return os.path.splitext(fname)[1].lower()

#     def __len__(self):
#         return len(self.feature_fnames)

#     def __getitem__(self, idx):
#         feature_fname = self.feature_fnames[idx]
#         features = np.load(os.path.join(self.features_dir, feature_fname))
#         return torch.from_numpy(features), torch.tensor(self.labels[idx])


# class ImgLabelDataset(Dataset):
#     def __init__(self, data_dir):
#         PIL.Image.init()
#         supported_ext = PIL.Image.EXTENSION.keys() | {'.npy'}

#         # self.images_dir = os.path.join(data_dir, 'images')
#         self.images_dir = os.path.join(data_dir, 'images')

#         # images
#         self._image_fnames = {
#             os.path.relpath(os.path.join(root, fname), start=self.images_dir)
#             for root, _dirs, files in os.walk(self.images_dir) for fname in files
#             }
#         self.image_fnames = sorted(
#             fname for fname in self._image_fnames if self._file_ext(fname) in supported_ext
#             )
#         # labels
#         fname = 'dataset.json'
#         with open(os.path.join(self.images_dir, fname), 'rb') as f:
#             labels = json.load(f)['labels']
#         labels = dict(labels)
#         labels = [labels[fname.replace('\\', '/')] for fname in self.image_fnames]
#         labels = np.array(labels)
#         self.labels = labels.astype({1: np.int64, 2: np.float32}[labels.ndim])


#     def _file_ext(self, fname):
#         return os.path.splitext(fname)[1].lower()

#     def __len__(self):
#         return len(self.image_fnames)

#     def __getitem__(self, idx):
#         image_fname = self.image_fnames[idx]
#         image_ext = self._file_ext(image_fname)
#         with open(os.path.join(self.images_dir, image_fname), 'rb') as f:
#             if image_ext == '.npy':
#                 image = np.load(f)
#                 image = image.reshape(-1, *image.shape[-2:])
#             elif image_ext == '.png' and pyspng is not None:
#                 image = pyspng.load(f.read())
#                 image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)
#             else:
#                 image = np.array(PIL.Image.open(f))
#                 image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)

#         return torch.from_numpy(image), torch.tensor(self.labels[idx])

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
import PIL.Image

try:
    import pyspng
except ImportError:
    pyspng = None


def _file_ext(fname):
    return os.path.splitext(fname)[1].lower()


class ImgVAELabelDataset(Dataset):
    """
    Dataset returning (image, latent feature, label) triplets.

    Expected layout (auto-detected):
        data_dir/
         ├── batik/          <-- raw images by class
         └── batik-dc-ae/    <-- AE latents (.npy) + dataset.json
    """
    def __init__(self, data_dir):
        PIL.Image.init()
        supported_ext = set(PIL.Image.EXTENSION.keys()) | {'.npy'}

        # Auto-detect directories
        self.images_dir = os.path.join(data_dir, 'images')
        self.features_dir = os.path.join(data_dir, 'vae-sd')

        if not os.path.isdir(self.images_dir) and os.path.isdir(os.path.join(data_dir, 'batik')):
            self.images_dir = os.path.join(data_dir, 'batik')

        if not os.path.isdir(self.features_dir) and os.path.isdir(os.path.join(data_dir, 'batik-dc-ae')):
            self.features_dir = os.path.join(data_dir, 'batik-dc-ae')

        if not os.path.isdir(self.images_dir):
            raise FileNotFoundError(f"Could not find images directory in {data_dir}")

        if not os.path.isdir(self.features_dir):
            raise FileNotFoundError(f"Could not find feature directory in {data_dir}")

        # Collect all image file names
        self._image_fnames = {
            os.path.relpath(os.path.join(root, fname), start=self.images_dir)
            for root, _dirs, files in os.walk(self.images_dir)
            for fname in files
        }
        self.image_fnames = sorted(
            fname for fname in self._image_fnames if _file_ext(fname) in supported_ext
        )

        # Collect all feature file names
        self._feature_fnames = {
            os.path.relpath(os.path.join(root, fname), start=self.features_dir)
            for root, _dirs, files in os.walk(self.features_dir)
            for fname in files
        }
        self.feature_fnames = sorted(
            fname for fname in self._feature_fnames if _file_ext(fname) in supported_ext
        )

        # Load labels
        label_file = os.path.join(self.features_dir, 'dataset.json')
        if not os.path.isfile(label_file):
            raise FileNotFoundError(f"dataset.json not found in {self.features_dir}")

        with open(label_file, 'rb') as f:
            labels = json.load(f)['labels']

        labels = dict(labels)
        labels = [labels[fname.replace('\\', '/')] for fname in self.feature_fnames]
        labels = np.array(labels)
        self.labels = labels.astype({1: np.int64, 2: np.float32}[labels.ndim])

    def __len__(self):
        assert len(self.image_fnames) >= len(self.feature_fnames), \
            f"More feature files than images: {len(self.feature_fnames)} > {len(self.image_fnames)}"
        return len(self.feature_fnames)

    def __getitem__(self, idx):
        image_fname = self.image_fnames[idx % len(self.image_fnames)]
        feature_fname = self.feature_fnames[idx]
        image_ext = _file_ext(image_fname)

        # Load image
        with open(os.path.join(self.images_dir, image_fname), 'rb') as f:
            if image_ext == '.npy':
                image = np.load(f)
                image = image.reshape(-1, *image.shape[-2:])
            elif image_ext == '.png' and pyspng is not None:
                image = pyspng.load(f.read())
                image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)
            else:
                image = np.array(PIL.Image.open(f))
                image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)

        # Load latent features
        features = np.load(os.path.join(self.features_dir, feature_fname))

        return torch.from_numpy(image), torch.from_numpy(features), torch.tensor(self.labels[idx])


class VAELabelDataset(Dataset):
    """
    Dataset returning (feature, label) pairs from a DC-AE / SD-VAE dataset.
    Works directly with batik-dc-ae/ structure.
    """
    def __init__(self, data_dir):
        PIL.Image.init()
        supported_ext = set(PIL.Image.EXTENSION.keys()) | {'.npy'}

        self.features_dir = os.path.join(data_dir, 'vae-sd')
        if not os.path.isdir(self.features_dir) and os.path.isdir(os.path.join(data_dir, 'batik-dc-ae')):
            self.features_dir = os.path.join(data_dir, 'batik-dc-ae')

        if not os.path.isdir(self.features_dir):
            raise FileNotFoundError(f"Could not find feature directory in {data_dir}")

        self._feature_fnames = {
            os.path.relpath(os.path.join(root, fname), start=self.features_dir)
            for root, _dirs, files in os.walk(self.features_dir)
            for fname in files
        }
        self.feature_fnames = sorted(
            fname for fname in self._feature_fnames if _file_ext(fname) in supported_ext
        )

        label_file = os.path.join(self.features_dir, 'dataset.json')
        with open(label_file, 'rb') as f:
            labels = json.load(f)['labels']

        labels = dict(labels)
        labels = [labels[fname.replace('\\', '/')] for fname in self.feature_fnames]
        labels = np.array(labels)
        self.labels = labels.astype({1: np.int64, 2: np.float32}[labels.ndim])

    def __len__(self):
        return len(self.feature_fnames)

    def __getitem__(self, idx):
        feature_fname = self.feature_fnames[idx]
        features = np.load(os.path.join(self.features_dir, feature_fname))
        return torch.from_numpy(features), torch.tensor(self.labels[idx])


class ImgLabelDataset(Dataset):
    """
    Dataset returning (image, label) pairs directly from an image folder tree.
    Works directly with batik/ structure.
    """
    def __init__(self, data_dir):
        PIL.Image.init()
        supported_ext = set(PIL.Image.EXTENSION.keys()) | {'.npy'}

        self.images_dir = os.path.join(data_dir, 'images')
        if not os.path.isdir(self.images_dir) and os.path.isdir(os.path.join(data_dir, 'batik')):
            self.images_dir = os.path.join(data_dir, 'batik')

        if not os.path.isdir(self.images_dir):
            raise FileNotFoundError(f"Could not find image directory in {data_dir}")

        self._image_fnames = {
            os.path.relpath(os.path.join(root, fname), start=self.images_dir)
            for root, _dirs, files in os.walk(self.images_dir)
            for fname in files
        }
        self.image_fnames = sorted(
            fname for fname in self._image_fnames if _file_ext(fname) in supported_ext
        )

        label_file = os.path.join(self.images_dir, 'dataset.json')
        if not os.path.isfile(label_file):
            raise FileNotFoundError(f"dataset.json not found in {self.images_dir}")

        with open(label_file, 'rb') as f:
            labels = json.load(f)['labels']

        labels = dict(labels)
        labels = [labels[fname.replace('\\', '/')] for fname in self.image_fnames]
        labels = np.array(labels)
        self.labels = labels.astype({1: np.int64, 2: np.float32}[labels.ndim])

    def __len__(self):
        return len(self.image_fnames)

    def __getitem__(self, idx):
        image_fname = self.image_fnames[idx]
        image_ext = _file_ext(image_fname)

        with open(os.path.join(self.images_dir, image_fname), 'rb') as f:
            if image_ext == '.npy':
                image = np.load(f)
                image = image.reshape(-1, *image.shape[-2:])
            elif image_ext == '.png' and pyspng is not None:
                image = pyspng.load(f.read())
                image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)
            else:
                image = np.array(PIL.Image.open(f))
                image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)

        return torch.from_numpy(image), torch.tensor(self.labels[idx])
