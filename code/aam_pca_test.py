# -*- coding: utf-8 -*-

""" Original, PCA-based Active Appearance Model (AAM) - Testing application"""

import sys
import os
import argparse
import matplotlib.pyplot as plt

from aam_pca import AamModel

def main(argv):
    plt.close('all')
    
    parser = argparse.ArgumentParser(description='Load an AAM model, fit and display reconstruction tests')
    parser.add_argument('aam_model', type=str, default=None, help='AAM model to load')
    parser.add_argument('--input_dir', help='input directory for training/testing data')
    parser.add_argument('--n', default=6, type=int, help='shape index to test (default: 6)')

    if len(sys.argv)==1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()
    aam_model = os.path.abspath(args.aam_model)
    input_dir = os.path.abspath(args.input_dir) if args.input_dir is not None else None
    n = args.n

    print('*** Testing AAM model ***')
    print('... aam_model: "{}"'.format(aam_model))
    print('... input_dir: "{}"'.format(input_dir))
    print('... n: {}'.format(n))

#    model = AamModel.load(aam_model)
#    if input_dir is not None:
#        model.setDataDir(input_dir)
    model = AamModel.load(aam_model, input_dir)
    n_s, n_t = model.getNumShapeParams(), model.getNumTextureParams()
    s = model[n]
    who = 'image n={}: {} (subject {}, {})'.format(n, s.name, s.subject_id, s.emotion_label)
    print('... ' + who)

    # Figures 1-2: the model itself (built without any expression label): mean + first PCA components
    model.displayTextureModel()
    plt.gcf().set_size_inches(9, 6)
    plt.gcf().suptitle('1. Texture model: mean face + first texture components ({} in total)'.format(n_t))
    model.displayShapeModel()
    plt.gcf().set_size_inches(9, 6)
    plt.gcf().suptitle('2. Shape model: mean shape + first shape components ({} in total)'.format(n_s))

    # Figures 3-6: encode image n into (p, lambda) parameters, keep only some of them, decode
    for k, (cs, ct, what) in enumerate([(None, None, 'all {} shape + all {} texture params: almost lossless'.format(n_s, n_t)),
                                        (3, None, 'only 3 shape params: the shape goes back towards the mean'),
                                        (None, 3, 'only 3 texture params: blurred skin, wrinkles lost'),
                                        (3, 3, 'only 3 + 3 params: close to the mean face')], start=3):
        model.testReconstruction(n, cs, ct)
        fig = plt.gcf()
        fig.set_size_inches(7, 7)
        fig.suptitle('{}. Reconstruction, {}\n{}'.format(k, what, who), fontsize=10)
        fig.subplots_adjust(top=0.86, hspace=0.35)
    plt.show()

if __name__ == '__main__':
    main(sys.argv)
