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
Predict compound properties (ADMET / QSAR) with DeepPurpose CompoundPred models.

Input is a TSV of molecules:  molName \t SMILES
Output is a TSV of scores:    molName \t endpointName \t score

Whether an endpoint is a probability or a continuous value is not encoded in the model name, so
it is read from the 'binary' key of each model config and reported in the output header file.
"""

import argparse, json, os, pickle

import numpy as np
import pandas as pd

from DeepPurpose import CompoundPred as models
from DeepPurpose.utils import data_process


def readMolecules(inputTsv):
  return pd.read_csv(inputTsv, sep='\t', header=None, dtype=str, names=['molName', 'smiles'])


def loadConfig(modelDir):
  with open(os.path.join(modelDir, 'config.pkl'), 'rb') as f:
    return pickle.load(f)


def predictModel(modelDir, smiles, batchSize=None):
  config = loadConfig(modelDir)
  net = models.model_pretrained(path_dir=modelDir)
  if batchSize:
    net.config['batch_size'] = batchSize

  # A dummy label is needed by data_process - it is not used for prediction
  df = data_process(X_drug=smiles, y=[0] * len(smiles), drug_encoding=config['drug_encoding'],
                    split_method='no_split')
  return np.array(net.predict(df)), bool(config.get('binary', False))


def parseArgs():
  parser = argparse.ArgumentParser(description='Predict compound properties with DeepPurpose')
  parser.add_argument('--inputTsv', required=True, help='TSV with molName and SMILES columns')
  parser.add_argument('--outFile', required=True, help='Output TSV with the predicted scores')
  parser.add_argument('--modelDirs', required=True, nargs='+', help='Model directories to use')
  parser.add_argument('--endpointNames', required=True, nargs='+',
                      help='Name given to each model in the output, in the same order')
  parser.add_argument('--batchSize', type=int, default=None, help='Prediction batch size')
  return parser.parse_args()


def main():
  args = parseArgs()
  if len(args.modelDirs) != len(args.endpointNames):
    raise ValueError('A name must be given for each model directory')

  mols = readMolecules(args.inputTsv)
  smiles = mols['smiles'].values

  rows, binaryDic = [], {}
  for modelDir, endpoint in zip(args.modelDirs, args.endpointNames):
    print(f'Predicting {endpoint} with {os.path.basename(modelDir)}')
    preds, isBinary = predictModel(modelDir, smiles, batchSize=args.batchSize)
    binaryDic[endpoint] = isBinary

    for molName, score in zip(mols['molName'].values, preds):
      rows.append((molName, endpoint, score))

  oDir = os.path.dirname(os.path.abspath(args.outFile))
  os.makedirs(oDir, exist_ok=True)
  pd.DataFrame(rows).to_csv(args.outFile, sep='\t', header=False, index=False)

  # Lets the protocol tell probabilities from continuous values in the summary
  with open(os.path.join(oDir, 'endpointTypes.json'), 'w') as f:
    json.dump(binaryDic, f, indent=2, sort_keys=True)

  print(f'{len(rows)} predictions written to {args.outFile}')


if __name__ == '__main__':
  main()
