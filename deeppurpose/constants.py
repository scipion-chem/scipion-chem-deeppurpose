# coding: latin-1
# **************************************************************************
# *
# * Authors:  Joaquin Algorta (joaquin.algorta@cnb.csic.es)
# *
# * Biocomputing Unit, CNB-CSIC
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

# Common constants
DEFAULT_VERSION = '0.1.5'

# Package dictionaries
DEEPPURPOSE_DIC = {'name': 'DeepPurpose', 'version': DEFAULT_VERSION, 'home': 'DEEPPURPOSE_HOME'}

# Directory (inside DEEPPURPOSE_HOME) where the pretrained models are downloaded
MODELS_DIR = 'models'

# A DeepPurpose model directory always contains these two files
MODEL_FILES = ['model.pt', 'config.pkl']

################################# PRETRAINED MODELS ####################################
# Names accepted by DeepPurpose.utils.download_pretrained_model (looked up lower-cased).
# 'Morgan_CNN_KIBA' is deliberately left out: upstream it shares its destination folder
# ('model_morgan_aac_kiba') with 'Morgan_AAC_KIBA', so asking for one silently returns the
# other. See the DEEPPURPOSE_KNOWLEDGE.md notes.
PRETRAINED_DTI_MODELS = [
  'MPNN_CNN_BindingDB', 'Morgan_CNN_BindingDB', 'CNN_CNN_BindingDB', 'Morgan_AAC_BindingDB',
  'Daylight_AAC_BindingDB', 'Transformer_CNN_BindingDB',
  'MPNN_CNN_BindingDB_IC50', 'Morgan_CNN_BindingDB_IC50', 'CNN_CNN_BindingDB_IC50',
  'Morgan_AAC_BindingDB_IC50', 'Daylight_AAC_BindingDB_IC50',
  'MPNN_CNN_DAVIS', 'Morgan_CNN_DAVIS', 'CNN_CNN_DAVIS', 'Morgan_AAC_DAVIS',
  'MPNN_AAC_DAVIS', 'Daylight_AAC_DAVIS',
  'MPNN_CNN_KIBA', 'Morgan_AAC_KIBA', 'Daylight_AAC_KIBA'
]

# The 5 BindingDB models DeepPurpose aggregates in its "one-liner" mode
ENSEMBLE_MODELS = ['MPNN_CNN_BindingDB', 'CNN_CNN_BindingDB', 'Morgan_CNN_BindingDB',
                   'Morgan_AAC_BindingDB', 'Daylight_AAC_BindingDB']

# Downloaded at installation time so the common runs need no network access
DEFAULT_MODELS = ENSEMBLE_MODELS

# Models trained on BindingDB/DAVIS predict in log (p) units, so they can be converted to nM.
# KIBA models output KIBA scores, which have no unit conversion.
LOG_SCALE_DATASETS = ['bindingdb', 'davis']

# Aggregation functions for the ensemble mode (DeepPurpose.oneliner naming)
ENSEMBLE_AGGS = ['agg_mean_max', 'mean', 'max_effect']

################################# PROPERTY (ADMET) MODELS ##############################
# Undocumented upstream: these only exist as keys of DeepPurpose.utils.name2ids.
# 16 endpoints x 3 architectures = 48 models, with no gaps.
# The model name is f'{prefix}_{architecture.lower()}_model'
ADMET_ENDPOINTS = [
  ('aqsoldb', 'Aqueous solubility (AqSolDB)'),
  ('bbb_molnet', 'Blood-brain barrier penetration (MolNet)'),
  ('bioavailability', 'Oral bioavailability'),
  ('caco2', 'Caco-2 permeability'),
  ('clearance_edrug3d', 'Clearance (eDrug3D)'),
  ('clintox', 'Clinical toxicity (ClinTox)'),
  ('cyp1a2', 'CYP1A2 inhibition'),
  ('cyp2c19', 'CYP2C19 inhibition'),
  ('cyp2c9', 'CYP2C9 inhibition'),
  ('cyp2d6', 'CYP2D6 inhibition'),
  ('cyp3a4', 'CYP3A4 inhibition'),
  ('half_life_edrug3d', 'Half-life (eDrug3D)'),
  ('hia', 'Human intestinal absorption'),
  ('lipo_az', 'Lipophilicity (AstraZeneca)'),
  ('pgp_inhibitor', 'P-glycoprotein inhibition'),
  ('ppbr', 'Plasma protein binding rate')
]

ADMET_ARCHITECTURES = ['Morgan', 'CNN', 'MPNN']


def getADMETModelName(endpointPrefix, architecture):
  """Build the DeepPurpose model name for an ADMET endpoint and architecture"""
  return f'{endpointPrefix}_{architecture.lower()}_model'


def isLogScaleModel(modelName):
  """Whether a pretrained model predicts in log (p) units, and therefore admits convert_y"""
  return any(ds in modelName.lower() for ds in LOG_SCALE_DATASETS)
