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
Download DeepPurpose pretrained models and record where they landed.

DeepPurpose chooses the name of the extracted folder itself and it cannot be derived from the
model name, so the mapping {modelName: modelDir} is stored in an index file for the plugin.

DeepPurpose's download_pretrained_model() checks neither the HTTP status nor a timeout, so a
failed download writes an HTML error page as the zip. Every model is therefore verified after
downloading and the script exits non-zero if any of them is incomplete.
"""

import argparse, json, os, sys

from DeepPurpose.utils import download_pretrained_model

MODEL_FILES = ['model.pt', 'config.pkl']
INDEX_FILE = 'downloadedModels.json'


def isModelDir(dirPath):
  return all(os.path.exists(os.path.join(dirPath, f)) for f in MODEL_FILES)


def readIndex(indexFile):
  if not os.path.exists(indexFile):
    return {}
  with open(indexFile) as f:
    return json.load(f)


def parseArgs():
  parser = argparse.ArgumentParser(description='Download DeepPurpose pretrained models')
  parser.add_argument('--models', required=True, nargs='+',
                      help='Names of the pretrained models to download')
  parser.add_argument('--outDir', required=True,
                      help='Directory where the models are stored')
  return parser.parse_args()


def main():
  args = parseArgs()
  os.makedirs(args.outDir, exist_ok=True)

  indexFile = os.path.join(args.outDir, INDEX_FILE)
  index, failed = readIndex(indexFile), []

  for modelName in args.models:
    key = modelName.lower()
    if key in index and isModelDir(index[key]):
      print(f'Model {modelName} already available in {index[key]}')
      continue

    print(f'Downloading pretrained model {modelName}...')
    try:
      # download_pretrained_model creates <save_dir>/pretrained_models/<folder> and returns it
      modelDir = os.path.abspath(download_pretrained_model(modelName, save_dir=args.outDir))
    except Exception as e:
      print(f'Download of "{modelName}" raised: {e}', file=sys.stderr)
      failed.append(modelName)
      continue

    if isModelDir(modelDir):
      index[key] = modelDir
    else:
      print(f'Download of "{modelName}" left no {" / ".join(MODEL_FILES)} in {modelDir}',
            file=sys.stderr)
      failed.append(modelName)

  with open(indexFile, 'w') as f:
    json.dump(index, f, indent=2, sort_keys=True)

  if failed:
    sys.exit(f'\nCould not download: {", ".join(failed)}.\n'
             f'DeepPurpose downloads these from dataverse.harvard.edu without checking the HTTP '
             f'status, so an unreachable or moved file is written as a corrupt zip. '
             f'Check the network access to that host and run the protocol again.')

  print(f'\n{len(args.models)} model(s) available in {args.outDir}')


if __name__ == '__main__':
  main()
