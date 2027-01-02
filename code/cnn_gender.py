# -*- coding: utf-8 -*-
"""Exercise 5 - CNN-based gender recognition on Cohn-Kanade.

Re-uses the classes of cnn_emotion.py: only the target changes (gender of the subject instead of
the expression). All images are used, whatever their expression label (Contempt included).

The subject-independent split is essential here: with a random split, a network can recognise the
*person* (seen in training) and output his/her gender, which says nothing about its ability to
recognise the gender of an unknown face.

Usage: uv run python cnn_gender.py ../cohn-kanade-organised -O ../results/ex5_cnn --model cnn -E 150
"""
import sys

from cnn_emotion import *   # noqa: F401,F403  (keras, numpy, base classes, run())

_g_ck_gender_dict = {0: 'Male', 1: 'Female'}
_g_ck_genders = {5:1, 10:1, 11:1, 14:1, 22:1, 26:1, 28:1, 29:1, 32:1, 34:1, 35:1, 37:0,
                 42:1, 44:0, 45:0, 46:1, 50:0, 51:1, 52:1, 53:0, 54:0, 55:1, 56:0, 57:1, 58:0,
                 59:1, 60:1, 61:1, 62:0, 63:0, 64:0, 65:1, 66:1, 67:1, 68:1, 69:1, 70:1, 71:1,
                 72:1, 73:0, 74:1, 75:0, 76:1, 77:1, 78:1, 79:1, 80:1, 81:0, 82:0, 83:1, 84:1,
                 85:1, 86:1, 87:1, 88:0, 89:0, 90:1, 91:1, 92:0, 93:0, 94:1, 95:1, 96:0, 97:0,
                 98:1, 99:0, 100:1, 101:0, 102:1, 103:1, 104:1, 105:0, 106:1, 107:0, 108:1,
                 109:1, 110:1, 111:1, 112:1, 113:0, 114:1, 115:1, 116:0, 117:1, 118:0, 119:0,
                 120:0, 121:1, 122:1, 124:1, 125:1, 126:0, 127:1, 128:1, 129:1, 130:1, 131:0,
                 132:0, 133:1, 134:0, 135:0, 136:1, 137:1, 138:1, 139:1, 147:1, 148:1, 149:1,
                 151:1, 154:1, 155:1, 156:1, 157:1, 158:1, 160:0, 501:1, 502:1, 503:1, 504:0,
                 505:0, 506:0, 895:1, 999:1}
_g_gender_labels = ['Male', 'Female']


class GenderTargetMixin:
    """Replaces the 7 expression labels by the 2 gender labels (the base class methods all use
    _g_emotion_labels / _g_emotion_map, so overriding them is enough)."""
    _g_emotion_labels = _g_gender_labels
    _g_emotion_map = {g: i for i, g in enumerate(_g_gender_labels)}

    def _target(self, subject_id, emotion_label):
        return _g_ck_genders.get(subject_id)


class CnnGenderAnalyzer(GenderTargetMixin, CnnFaceAnalyzer):
    pass


class TransferGenderAnalyzer(GenderTargetMixin, TransferFaceAnalyzer):
    pass


class XceptionGenderAnalyzer(GenderTargetMixin, XceptionFaceAnalyzer):
    pass


class ViTGenderAnalyzer(GenderTargetMixin, ViTFaceAnalyzer):
    pass


class ConvNeXtGenderAnalyzer(GenderTargetMixin, ConvNeXtFaceAnalyzer):
    pass


class CnnGpuGenderAnalyzer(GenderTargetMixin, CnnGpuFaceAnalyzer):
    pass


class TransferGpuGenderAnalyzer(GenderTargetMixin, TransferGpuFaceAnalyzer):
    pass


GENDER_ANALYZERS = {'cnn': CnnGenderAnalyzer, 'transfer': TransferGenderAnalyzer,
                    'xception': XceptionGenderAnalyzer, 'vit': ViTGenderAnalyzer, 'convnext': ConvNeXtGenderAnalyzer,
                    'cnn_gpu': CnnGpuGenderAnalyzer, 'transfer_gpu': TransferGpuGenderAnalyzer}


def main(argv):
    run(argv, GENDER_ANALYZERS, 'cnn_face_gender.model')


if __name__ == '__main__':
    main(sys.argv)
