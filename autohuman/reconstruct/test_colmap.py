import unittest

from autohuman.reconstruct.colmap import SIFT_SWITCHES, adapt_switches


class ColmapTests(unittest.TestCase):
    def test_keep_native_spelling_if_supported(self):
        args = ['--FeatureMatching.guided_matching', '1', '--FeatureMatching.use_gpu', '1']
        self.assertEqual(adapt_switches(args, '\n'.join(SIFT_SWITCHES)), args)

    def test_legacy_spelling_preserves_values_and_other_options(self):
        args = ['--FeatureExtraction.use_gpu', '1', '--SiftExtraction.max_image_size', '4000']
        self.assertEqual(adapt_switches(args, '--SiftExtraction.use_gpu arg (=1)'),
                         ['--SiftExtraction.use_gpu', '1', '--SiftExtraction.max_image_size', '4000'])
        args = ['--FeatureMatching.use_gpu', '1', '--FeatureMatching.guided_matching', '1']
        self.assertEqual(adapt_switches(args, '\n'.join(SIFT_SWITCHES.values())),
                         ['--SiftMatching.use_gpu', '1', '--SiftMatching.guided_matching', '1'])

    def test_reject_unrecognized_options_without_dropping_them(self):
        with self.assertRaisesRegex(ValueError, 'FeatureExtraction.use_gpu'):
            adapt_switches(['--FeatureExtraction.use_gpu', '1'], '--FeatureExtraction.use_gpu_index')


if __name__ == '__main__':
    unittest.main()
