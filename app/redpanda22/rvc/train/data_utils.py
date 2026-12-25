import os
import numpy as np
import soundfile as sf
import torch
import torch.utils.data

from rvc.train.mel_processing import spectrogram_torch
from rvc.train.utils import load_filepaths_and_text, load_wav_to_torch


class TextAudioLoaderMultiNSFsid(torch.utils.data.Dataset):
    """
    Dataset that loads text and audio pairs.

    Args:
        hparams: Hyperparameters.
    """

    def __init__(self, hparams, compute_spec=True):
        self.audiopaths_and_text = load_filepaths_and_text(hparams.training_files)
        self.max_wav_value = hparams.max_wav_value
        self.sample_rate = hparams.sample_rate
        self.filter_length = hparams.filter_length
        self.hop_length = hparams.hop_length
        self.win_length = hparams.win_length
        self.sample_rate = hparams.sample_rate
        self.compute_spec = compute_spec
        self.stft_pad = (self.filter_length - self.hop_length) // 2
        self.max_sample_frames = 900
        self.min_text_len = getattr(hparams, "min_text_len", 1)
        self.max_text_len = getattr(hparams, "max_text_len", 5000)
        self._filter()

    def _filter(self):
        """
        Filters audio paths and text pairs based on text length.
        """
        audiopaths_and_text_new = []
        lengths = []
        self.speaker_ids = set()
        for audiopath, text, pitch, pitchf, dv in self.audiopaths_and_text:
            if self.min_text_len <= len(text) and len(text) <= self.max_text_len:
                sid = int(dv)
                if sid < 0:
                    raise ValueError(f"Negative speaker ID {sid} for {audiopath}")
                self.speaker_ids.add(sid)
                audiopaths_and_text_new.append([audiopath, text, pitch, pitchf, sid])
                audio_info = sf.info(audiopath)
                if audio_info.format == "FLAC" or audio_info.subtype in {"FLOAT", "PCM_16"}:
                    length = audio_info.frames // self.hop_length
                else:
                    length = os.path.getsize(audiopath) // (3 * self.hop_length)
                lengths.append(min(length, self.max_sample_frames))
        self.audiopaths_and_text = audiopaths_and_text_new
        self.lengths = lengths

    def get_audio_text_pair(self, audiopath_and_text):
        """
        Loads and processes audio and text data for a single pair.

        Args:
            audiopath_and_text (list): List containing audio path, text, pitch, pitchf, and speaker ID.
        """
        file = audiopath_and_text[0]
        phone = audiopath_and_text[1]
        pitch = audiopath_and_text[2]
        pitchf = audiopath_and_text[3]
        dv = audiopath_and_text[4]

        phone, pitch, pitchf = self.get_labels(phone, pitch, pitchf)
        spec, wav = self.get_audio(file)
        dv = torch.LongTensor([dv])

        len_phone = phone.size()[0]
        if self.compute_spec:
            len_spec = spec.size()[-1]
            if len_phone != len_spec:
                len_min = min(len_phone, len_spec)
                len_wav = len_min * self.hop_length

                spec = spec[:, :len_min]
                wav = wav[:, :len_wav]

                phone = phone[:len_min, :]
                pitch = pitch[:len_min]
                pitchf = pitchf[:len_min]
        else:
            # spec holds the reflect-padded waveform for batched GPU STFT.
            len_spec = (spec.size(-1) - self.filter_length) // self.hop_length + 1
            len_min = min(len_phone, len_spec)
            len_wav = len_min * self.hop_length
            spec = spec[:, : len_wav + 2 * self.stft_pad]
            if len_phone != len_spec:
                wav = wav[:, :len_wav]
                phone = phone[:len_min, :]
                pitch = pitch[:len_min]
                pitchf = pitchf[:len_min]

        return (spec, wav, phone, pitch, pitchf, dv)

    def get_labels(self, phone, pitch, pitchf):
        """
        Loads and processes phoneme, pitch, and pitchf labels.

        Args:
            phone (str): Path to phoneme label file.
            pitch (str): Path to pitch label file.
            pitchf (str): Path to pitchf label file.
        """
        phone = np.load(phone)
        phone = np.repeat(phone, 2, axis=0)
        pitch = np.load(pitch)
        pitchf = np.load(pitchf)
        n_num = min(phone.shape[0], pitch.shape[0], pitchf.shape[0], self.max_sample_frames)
        phone = phone[:n_num, :]
        pitch = pitch[:n_num]
        pitchf = pitchf[:n_num]
        phone = torch.FloatTensor(phone)
        pitch = torch.LongTensor(pitch)
        pitchf = torch.FloatTensor(pitchf)
        return phone, pitch, pitchf

    def get_audio(self, filename):
        """
        Loads and processes audio data.

        Args:
            filename (str): Path to audio file.
        """
        audio, sample_rate = load_wav_to_torch(filename)
        if sample_rate != self.sample_rate:
            raise ValueError(
                f"{sample_rate} SR doesn't match target {self.sample_rate} SR"
            )
        audio = audio[: self.max_sample_frames * self.hop_length]
        audio_norm = audio.unsqueeze(0)
        if not self.compute_spec:
            wav_padded = torch.nn.functional.pad(
                audio_norm.unsqueeze(1),
                (self.stft_pad, self.stft_pad),
                mode="reflect",
            ).squeeze(1)
            return wav_padded, audio_norm
        spec = spectrogram_torch(
            audio_norm,
            self.filter_length,
            self.hop_length,
            self.win_length,
            center=False,
        )
        spec = torch.squeeze(spec, 0)
        return spec, audio_norm

    def __getitem__(self, index):
        """
        Returns a single audio-text pair.

        Args:
            index (int): Index of the data sample.
        """
        return self.get_audio_text_pair(self.audiopaths_and_text[index])

    def __len__(self):
        """
        Returns the length of the dataset.
        """
        return len(self.audiopaths_and_text)


class TextAudioCollateMultiNSFsid:
    """
    Collates text and audio data for training.

    Args:
        return_ids (bool, optional): Whether to return sample IDs. Defaults to False.
    """

    def __init__(
        self, return_ids=False, defer_spec=False, filter_length=0, hop_length=0,
        pad_to_frames=0, max_frames=None,
    ):
        self.return_ids = return_ids
        self.defer_spec = defer_spec
        self.filter_length = filter_length
        self.hop_length = hop_length
        self.pad_to_frames = pad_to_frames
        self.max_frames = max_frames

    def __call__(self, batch):
        """
        Collates a batch of data samples.

        Args:
            batch (list): List of data samples.
        """
        if self.defer_spec:
            frame_counts = [
                (x[0].size(1) - self.filter_length) // self.hop_length + 1
                for x in batch
            ]
        else:
            frame_counts = [x[0].size(1) for x in batch]
        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor(frame_counts), dim=0, descending=True
        )
        order = ids_sorted_decreasing.tolist()
        rows = [batch[i] for i in order]
        device = rows[0][0].device

        max_spec_len = max(x[0].size(1) for x in rows)
        max_wave_len = max(x[1].size(1) for x in rows)
        max_phone_len = max(x[2].size(0) for x in rows)
        if self.pad_to_frames:
            # Only extend the padded dimensions. The masks and slice bounds use
            # the original lengths, including for the deferred waveform STFT.
            longest = max(frame_counts)
            multiple = self.pad_to_frames
            padded = ((longest + multiple - 1) // multiple) * multiple
            if self.max_frames:
                padded = min(padded, self.max_frames // len(rows))
            extra = max(0, padded - longest)
            max_phone_len += extra
            max_spec_len += extra * (self.hop_length if self.defer_spec else 1)
        spec_lengths = torch.LongTensor([frame_counts[i] for i in order])
        wave_lengths = torch.LongTensor([x[1].size(1) for x in rows])
        spec_padded = torch.zeros(
            len(rows), rows[0][0].size(0), max_spec_len, device=device
        )
        wave_padded = torch.zeros(len(rows), 1, max_wave_len, device=device)

        phone_lengths = torch.LongTensor([x[2].size(0) for x in rows])
        phone_padded = torch.zeros(
            len(rows), max_phone_len, rows[0][2].shape[1], device=device
        )
        pitch_padded = torch.zeros(
            len(rows), max_phone_len, dtype=torch.long, device=device
        )
        pitchf_padded = torch.zeros(len(rows), max_phone_len, device=device)
        sid = torch.cat([row[5] for row in rows])

        for i, (spec, wave, phone, pitch, pitchf, _) in enumerate(rows):
            spec_padded[i, :, : spec.size(1)] = spec
            wave_padded[i, :, : wave.size(1)] = wave
            phone_padded[i, : phone.size(0), :] = phone
            pitch_padded[i, : pitch.size(0)] = pitch
            pitchf_padded[i, : pitchf.size(0)] = pitchf

        return (
            phone_padded,
            phone_lengths,
            pitch_padded,
            pitchf_padded,
            spec_padded,
            spec_lengths,
            wave_padded,
            wave_lengths,
            sid,
        )


class DistributedBucketSampler(torch.utils.data.distributed.DistributedSampler):
    """
    Distributed sampler that groups data into buckets based on length.

    Args:
        dataset (torch.utils.data.Dataset): Dataset to sample from.
        batch_size (int): Batch size.
        boundaries (list): List of length boundaries for buckets.
        num_replicas (int, optional): Number of processes participating in distributed training. Defaults to None.
        rank (int, optional): Rank of the current process. Defaults to None.
        shuffle (bool, optional): Whether to shuffle the data. Defaults to True.
        max_frames (int, optional): Maximum batch size times the longest clip of a bucket, in frames. Defaults to None.
    """

    def __init__(
        self,
        dataset,
        batch_size,
        boundaries,
        num_replicas=None,
        rank=None,
        shuffle=True,
        max_frames=None,
    ):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.lengths = dataset.lengths
        self.batch_size = batch_size
        self.boundaries = boundaries
        self.max_frames = max_frames

        self.buckets, self.num_samples_per_bucket = self._create_buckets()
        self.total_size = sum(self.num_samples_per_bucket)
        self.num_samples = self.total_size // self.num_replicas
        self.start_batch = 0

    def set_epoch(self, epoch, start_batch=0):
        super().set_epoch(epoch)
        self.start_batch = start_batch

    def _create_buckets(self):
        """
        Creates buckets of data samples based on length.
        """
        buckets = [[] for _ in range(len(self.boundaries) - 1)]
        for i in range(len(self.lengths)):
            length = self.lengths[i]
            idx_bucket = self._bisect(length)
            if idx_bucket != -1:
                buckets[idx_bucket].append(i)

        for i in range(len(buckets) - 1, -1, -1):  #
            if len(buckets[i]) == 0:
                buckets.pop(i)
                self.boundaries.pop(i + 1)

        def bucket_batch_size(bucket):
            if not self.max_frames:
                return self.batch_size
            longest = max(self.lengths[idx] for idx in bucket)
            return max(1, min(self.batch_size, self.max_frames // longest))

        def bucket_batches(bucket):
            total_bs = self.num_replicas * bucket_batch_size(bucket)
            return (len(bucket) + total_bs - 1) // total_bs

        # Merge buckets smaller than one global batch into adjacent buckets so
        # large batch sizes do not tile a handful of clips dozens of times in a
        # single step, while keeping at least 3 batches per epoch when possible.
        min_batches = min(3, sum(bucket_batches(bucket) for bucket in buckets))
        while len(buckets) > 1:
            sparse = [
                i
                for i, bucket in enumerate(buckets)
                if len(bucket) < self.num_replicas * bucket_batch_size(bucket)
            ]
            if not sparse:
                break
            sparse.sort(
                key=lambda idx: len(buckets[idx])
                / (self.num_replicas * bucket_batch_size(buckets[idx]))
            )
            merged_any = False
            for i in sparse:
                candidates = []
                if i + 1 < len(buckets):
                    candidates.append(i + 1)
                if i - 1 >= 0:
                    candidates.append(i - 1)
                # Prefer merging into another sparse neighbor, otherwise the next
                # longer bucket so the larger bucket's max length does not grow.
                candidates.sort(
                    key=lambda j: (
                        0
                        if len(buckets[j]) < self.num_replicas * bucket_batch_size(buckets[j])
                        else 1,
                        0 if j > i else 1,
                    )
                )
                for j in candidates:
                    low, high = (i, j) if i < j else (j, i)
                    merged = buckets[low] + buckets[high]
                    new_total = (
                        sum(
                            bucket_batches(bucket)
                            for idx, bucket in enumerate(buckets)
                            if idx not in (low, high)
                        )
                        + bucket_batches(merged)
                    )
                    if new_total >= min_batches:
                        buckets[low] = merged
                        buckets.pop(high)
                        self.boundaries.pop(high)
                        merged_any = True
                        break
                if merged_any:
                    break
            if not merged_any:
                break

        self.bucket_batch_sizes = [bucket_batch_size(bucket) for bucket in buckets]
        self.max_bucket_duplication = max(
            (
                (self.num_replicas * bs) / len(bucket)
                if len(bucket) < self.num_replicas * bs
                else 1.0
                for bucket, bs in zip(buckets, self.bucket_batch_sizes)
            ),
            default=1.0,
        )
        num_samples_per_bucket = []
        for i in range(len(buckets)):
            len_bucket = len(buckets[i])
            total_batch_size = self.num_replicas * self.bucket_batch_sizes[i]
            rem = (
                total_batch_size - (len_bucket % total_batch_size)
            ) % total_batch_size
            num_samples_per_bucket.append(len_bucket + rem)
        return buckets, num_samples_per_bucket

    def __iter__(self):
        """
        Iterates over batches of data samples.
        """
        g = torch.Generator()
        g.manual_seed(self.epoch)

        indices = []
        if self.shuffle:
            for bucket in self.buckets:
                indices.append(torch.randperm(len(bucket), generator=g).tolist())
        else:
            for bucket in self.buckets:
                indices.append(list(range(len(bucket))))

        batches = []
        for i in range(len(self.buckets)):
            bucket = self.buckets[i]
            len_bucket = len(bucket)
            ids_bucket = indices[i]
            num_samples_bucket = self.num_samples_per_bucket[i]

            rem = num_samples_bucket - len_bucket
            ids_bucket = (
                ids_bucket
                + ids_bucket * (rem // len_bucket)
                + ids_bucket[: (rem % len_bucket)]
            )

            batch_size = self.bucket_batch_sizes[i]
            total_batch_size = self.num_replicas * batch_size
            for j in range(len(ids_bucket) // total_batch_size):
                global_ids = ids_bucket[
                    j * total_batch_size : (j + 1) * total_batch_size
                ]
                # Pair adjacent clip lengths across ranks so no GPU pads far longer
                # than its peers on the same step, while preserving full[::R] == rank.
                global_ids.sort(key=lambda idx: self.lengths[bucket[idx]], reverse=True)
                rank_ids = global_ids[self.rank :: self.num_replicas]
                batches.append([bucket[idx] for idx in rank_ids])

        if self.shuffle:
            batch_ids = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in batch_ids]
        self.batches = batches

        assert sum(len(batch) for batch in self.batches) == self.num_samples
        return iter(self.batches[self.start_batch :])

    def _bisect(self, x, lo=0, hi=None):
        """
        Performs binary search to find the bucket index for a given length.

        Args:
            x (int): Length to find the bucket for.
            lo (int, optional): Lower bound of the search range. Defaults to 0.
            hi (int, optional): Upper bound of the search range. Defaults to None.
        """
        if hi is None:
            hi = len(self.boundaries) - 1

        if hi > lo:
            mid = (hi + lo) // 2
            if self.boundaries[mid] < x and x <= self.boundaries[mid + 1]:
                return mid
            elif x <= self.boundaries[mid]:
                return self._bisect(x, lo, mid)
            else:
                return self._bisect(x, mid + 1, hi)
        else:
            return -1

    def __len__(self):
        """
        Returns the length of the sampler.
        """
        return sum(
            num_samples // (self.num_replicas * batch_size)
            for num_samples, batch_size in zip(
                self.num_samples_per_bucket, self.bucket_batch_sizes
            )
        )
