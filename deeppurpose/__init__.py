# **************************************************************************
# *
# * Authors:     Joaquin Algorta (joaquin.algorta@cnb.csic.es)
# *
# * Unidad de Bioinformatica of Centro Nacional de Biotecnologia, CSIC
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# * All comments concerning this program package may be sent to the
# * e-mail address 'scipion@cnb.csic.es'
# *
# **************************************************************************
"""
This package contains protocols for using DeepPurpose models to predict drug-target
interactions and compound ADMET properties
"""

# General imports
import json, os, pickle

# Scipion em imports
import pwem
from scipion.install.funcs import InstallHelper

# Plugin imports
from pwchem import Plugin as pwchemPlugin
from .bibtex import _bibtexStr
from .constants import *

# Plugin variables
_logo = ''


class Plugin(pwchemPlugin):
	"""
	"""
	_dpHome = os.path.join(pwem.Config.EM_ROOT, DEEPPURPOSE_DIC['name'] + '-' + DEEPPURPOSE_DIC['version'])

	@classmethod
	def _defineVariables(cls):
		cls._defineEmVar(DEEPPURPOSE_DIC['home'], cls._dpHome)

	@classmethod
	def defineBinaries(cls, env):
		"""
		This function defines the binaries for each package.
		"""
		cls.addDeepPurposePackage(env)

	@classmethod
	def addDeepPurposePackage(cls, env, default=True):
		""" This function provides the necessary commands for installing DeepPurpose. """
		installer = InstallHelper(DEEPPURPOSE_DIC['name'], packageHome=cls.getVar(DEEPPURPOSE_DIC['home']),
															packageVersion=DEEPPURPOSE_DIC['version'])

		# DeepPurpose pins are from 2020: pandas>=2.0 breaks process_BindingDB (error_bad_lines) and
		# descriptastorus is missing from its requirements.txt although rdkit_2d_normalized needs it.
		installer.getCondaEnvCommand(pythonVersion='3.8', requirementsFile=False) \
			.addCommand(f'{cls.getEnvActivationCommand(DEEPPURPOSE_DIC)} && '
									f'pip install torch "pandas<2.0" "numpy<2" && '
									f'pip install git+https://github.com/bp-kelley/descriptastorus && '
									f'pip install DeepPurpose=={DEEPPURPOSE_DIC["version"]}', 'DEEPPURPOSE_INSTALLED') \
			.addCommand(f'{cls.getEnvActivationCommand(DEEPPURPOSE_DIC)} && '
									f'python {cls.getScriptsDir("deeppurpose_download.py")} '
									f'--models {" ".join(DEFAULT_MODELS)} --outDir {cls.getModelsDir()}',
									'DEEPPURPOSE_MODELS') \
			.addPackage(env, ['conda', 'pip'], default=default)

	# ---------------------------------- Protocol functions-----------------------
	@classmethod
	def getScriptsDir(cls, scriptName):
		return cls.getPluginHome(f'scripts/{scriptName}')

	@classmethod
	def getPluginHome(cls, path=""):
		import deeppurpose
		fnDir = os.path.split(deeppurpose.__file__)[0]
		return os.path.join(fnDir, path)

	# ---------------------------------- Models functions-----------------------
	@classmethod
	def getModelsDir(cls, path=''):
		"""Directory where download_pretrained_model extracts the models"""
		# getVar is None until the plugin is registered, so fall back to the default location
		home = cls.getVar(DEEPPURPOSE_DIC['home']) or cls.getDefPath(DEEPPURPOSE_DIC)
		return os.path.abspath(os.path.join(home, MODELS_DIR, path))

	@classmethod
	def getModelsIndexFile(cls):
		"""JSON index {modelName: modelDir} written by scripts/deeppurpose_download.py.
		An index is needed because DeepPurpose chooses the extracted folder name itself and it is
		not derivable from the model name ('mpnn_cnn_bindingdb' extracts to 'model_MPNN_CNN')."""
		return cls.getModelsDir('downloadedModels.json')

	@classmethod
	def getModelsIndex(cls):
		iFile = cls.getModelsIndexFile()
		if not os.path.exists(iFile):
			return {}

		with open(iFile) as f:
			index = json.load(f)
		return {name: mDir for name, mDir in index.items() if cls.isModelDir(mDir)}

	@classmethod
	def getModelDir(cls, modelName):
		"""Local directory of a downloaded model, or None if it is not (completely) there"""
		return cls.getModelsIndex().get(modelName.lower(), None)

	@classmethod
	def isModelDir(cls, dirPath):
		"""A DeepPurpose model is a directory containing model.pt and config.pkl"""
		return all(os.path.exists(os.path.join(dirPath, f)) for f in MODEL_FILES)

	@classmethod
	def getModelConfig(cls, modelDir):
		"""Return the config dictionary stored by model.save_model()"""
		with open(os.path.join(modelDir, 'config.pkl'), 'rb') as f:
			return pickle.load(f)

	@classmethod
	def getLocalModels(cls):
		"""Names of the models already downloaded"""
		return sorted(cls.getModelsIndex().keys())
