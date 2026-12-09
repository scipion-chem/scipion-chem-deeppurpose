# **************************************************************************
# *
# * Authors:     Joaquin Algorta (joaquin.algorta@cnb.csic.es)
# *
# * Unidad de Bioinformatica of Centro Nacional de Biotecnologia , CSIC
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# **************************************************************************
"""
Predict drug-target interactions with one or several DeepPurpose models.

Input is a TSV of index-aligned pairs: seqName \t molName \t sequence \t SMILES
Output is a TSV of scores:            molName \t seqName \t score

model.predict() is used instead of DTI.repurpose()/DTI.virtual_screening(), which print tables
and write their own files, and instead of oneliner, whose save_dir handling is broken. The
ensemble aggregation reproduces DeepPurpose.oneliner's formulas.
"""

import argparse, os, pickle, sys

import numpy as np
import pandas as pd

from DeepPurpose import DTI as models
from DeepPurpose.utils import convert_y_unit, data_process_repurpose_virtual_screening


def readPairs(inputTsv):
  return pd.read_csv(inputTsv, sep='\t', header=None, dtype=str,
                     names=['seqName', 'molName', 'sequence', 'smiles'])


def loadConfig(modelDir):
  with open(os.path.join(modelDir, 'config.pkl'), 'rb') as f:
    return pickle.load(f)


def checkModel(modelDir, expected):
  """Guard against the upstream name collisions: two model names can share one destination
  folder (Morgan_CNN_KIBA and Morgan_AAC_KIBA do), so the model actually loaded may not be the
  one that was asked for. The config is the ground truth."""
  config = loadConfig(modelDir)
  got = (str(config.get('drug_encoding')).lower(), str(config.get('target_encoding')).lower())
  if expected and got != tuple(e.lower() for e in expected):
    sys.exit(f'Model directory {modelDir} holds a {got[0]}/{got[1]} model, but '
             f'{expected[0]}/{expected[1]} was requested. This is an upstream naming collision: '
             f'remove that directory and download the model again.')
  return config


def predictModel(modelDir, drugs, targets, batchSize=None, expected=None):
  """Raw predictions of a single model over the index-aligned (drug, target) pairs"""
  config = checkModel(modelDir, expected)
  net = models.model_pretrained(path_dir=modelDir)
  if batchSize:
    net.config['batch_size'] = batchSize

  df = data_process_repurpose_virtual_screening(drugs, targets, config['drug_encoding'],
                                                config['target_encoding'], 'virtual screening')
  return np.array(net.predict(df)), bool(config.get('binary', False))


def aggregate(preds, agg, convertY):
  """DeepPurpose.oneliner aggregation. With convertY the scores are affinities in nM, where
  lower is better, so the "best effect" is the minimum; otherwise higher is better."""
  preds = np.array(preds)
  if agg == 'mean':
    return np.mean(preds, axis=0)
  elif agg == 'max_effect':
    return np.min(preds, axis=0) if convertY else np.max(preds, axis=0)
  elif agg == 'agg_mean_max':
    best = np.min(preds, axis=0) if convertY else np.max(preds, axis=0)
    return (best + np.mean(preds, axis=0)) / 2
  sys.exit(f'Unknown aggregation function "{agg}"')


def parseArgs():
  parser = argparse.ArgumentParser(description='Predict interactions with DeepPurpose models')
  parser.add_argument('--inputTsv', required=True,
                      help='TSV with seqName, molName, sequence and SMILES columns')
  parser.add_argument('--outFile', required=True, help='Output TSV with the predicted scores')
  parser.add_argument('--modelDirs', required=True, nargs='+',
                      help='Model directories to predict with. Several means ensemble')
  parser.add_argument('--expectedEncodings', nargs='*', default=None,
                      help='drugEncoding targetEncoding expected for each model directory, as a '
                           'flat list of pairs, to detect upstream naming collisions')
  parser.add_argument('--agg', default='agg_mean_max',
                      choices=['agg_mean_max', 'mean', 'max_effect'],
                      help='How to aggregate the predictions of several models')
  parser.add_argument('--convertY', action='store_true',
                      help='Convert the predictions from log (p) units to nM')
  parser.add_argument('--batchSize', type=int, default=None, help='Prediction batch size')
  return parser.parse_args()


def main():
  args = parseArgs()
  pairs = readPairs(args.inputTsv)
  drugs, targets = pairs['smiles'].values, pairs['sequence'].values

  expected = None
  if args.expectedEncodings:
    expected = [tuple(args.expectedEncodings[i:i + 2])
                for i in range(0, len(args.expectedEncodings), 2)]

  allPreds, binaries = [], []
  for i, modelDir in enumerate(args.modelDirs):
    print(f'Predicting with model {i + 1}/{len(args.modelDirs)}: {os.path.basename(modelDir)}')
    preds, isBinary = predictModel(modelDir, drugs, targets, batchSize=args.batchSize,
                                   expected=expected[i] if expected else None)
    # Binary models output probabilities, which have no unit to convert
    if args.convertY and not isBinary:
      preds = convert_y_unit(preds, 'p', 'nM')

    allPreds.append(preds)
    binaries.append(isBinary)

  scores = allPreds[0] if len(allPreds) == 1 else aggregate(allPreds, args.agg, args.convertY)

  oDir = os.path.dirname(os.path.abspath(args.outFile))
  os.makedirs(oDir, exist_ok=True)
  pd.DataFrame({'molName': pairs['molName'], 'seqName': pairs['seqName'], 'score': scores}) \
    .to_csv(args.outFile, sep='\t', header=False, index=False)

  print(f'{len(scores)} predictions written to {args.outFile}')


if __name__ == '__main__':
  main()
