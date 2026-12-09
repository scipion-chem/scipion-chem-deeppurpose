# **************************************************************************
# *
# * Authors:     Joaquin Algorta (joaquin.algorta@cnb.csic.es)
# *
# * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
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
import json, os

from pwem.protocols import EMProtocol
from pyworkflow.object import Float
from pyworkflow.protocol import params

from pwchem import Plugin as pwchemPlugin
from pwchem.constants import OPENBABEL_DIC

from .. import Plugin as deeppurposePlugin
from ..constants import (ADMET_ARCHITECTURES, ADMET_ENDPOINTS, DEEPPURPOSE_DIC,
                         getADMETModelName)

# Separator of the endpoint summary lines
SEP = ' | '


class ProtDeepPurposeLigandProperty(EMProtocol):
  """
  AI Generated:

This protocol predicts ADMET and physicochemical properties of a set of small molecules using the
compound property models of the DeepPurpose deep learning library
(https://github.com/kexinhuang12345/DeepPurpose).

No protein is involved: each molecule is scored on its own, from its SMILES, which makes this a
cheap annotation step that can be run over a whole library before any docking or screening.

Overview
--------
A DeepPurpose compound property model encodes the molecule and passes the embedding to a
multilayer perceptron that predicts a single endpoint. Several endpoints can be predicted in the
same run: each one is an independent pretrained model, and each one adds its own attribute to the
output molecules.

The protocol only annotates, it does not filter. Use the pwchem ligand filtering protocols
afterwards to select molecules on the predicted values, so that the thresholds stay visible and
editable in the workflow.

Endpoints
---------
Sixteen endpoints are available, each trained with three alternative architectures (Morgan
fingerprints, CNN on the SMILES, and MPNN on the molecular graph):

- Solubility and lipophilicity:
  * Aqueous solubility (AqSolDB)
  * Lipophilicity (AstraZeneca)

- Absorption and permeability:
  * Caco-2 permeability
  * Human intestinal absorption
  * Oral bioavailability
  * P-glycoprotein inhibition

- Distribution:
  * Blood-brain barrier penetration (MolNet)
  * Plasma protein binding rate

- Metabolism:
  * CYP1A2, CYP2C9, CYP2C19, CYP2D6 and CYP3A4 inhibition

- Excretion and toxicity:
  * Clearance (eDrug3D)
  * Half-life (eDrug3D)
  * Clinical toxicity (ClinTox)

Add an endpoint by choosing the property and the architecture and pressing "Add endpoint". Morgan
is the cheapest architecture and runs comfortably on CPU.

Score Units
-----------
Whether an endpoint is a classification or a regression is a property of the model, not of its
name. Classifications (the CYPs, blood-brain barrier, intestinal absorption, P-glycoprotein,
clinical toxicity and bioavailability) return a probability between 0 and 1. Regressions
(solubility, Caco-2, lipophilicity, clearance, half-life and plasma protein binding) return a
continuous value in the units of their training set, so for instance the solubility model returns
a logS value. The protocol reads this from the model itself and reports it in the summary.

Workflow
--------
1. Input the ligands, either as a SetOfSmallMolecules or as a SmallMoleculesLibrary.
2. Add one or more endpoints to the list of properties to predict.
3. Download the corresponding models if they are not already available locally.
4. Convert the input molecules to SMILES using OpenBabel (skipped for a library, already in SMI).
5. Predict each endpoint over all the molecules.
6. Annotate the input objects with the predicted values.

Output
------
- outputSmallMolecules (when the input was a SetOfSmallMolecules):
    A copy of the input molecules with one attribute per predicted endpoint, named
    DeepPurpose_<endpoint>_<architecture>.

- outputLibrary (when the input was a SmallMoleculesLibrary):
    A copy of the input library with one extra column per predicted endpoint.

Key Features
------------
- Several endpoints predicted in a single run
- Works on both molecule sets and large SMI libraries
- Models are downloaded once and reused across protocols and projects
- Annotation only, so it composes with any of the pwchem filtering protocols
- CPU and GPU execution

Use Cases
---------
- Filtering a library on drug-likeness before an expensive docking campaign
- Flagging metabolic liabilities (CYP inhibition) among docking hits
- Prioritising compounds for a central nervous system target by predicted brain penetration
- Annotating a set of candidates with ADMET properties for reporting

Notes
-----
- These models are not documented upstream: they are distributed with DeepPurpose but appear in
  neither its README nor its publication. They are included here because they are trained and
  freely available, but no benchmark of their accuracy is provided by the authors.
- Each endpoint was trained on a public dataset of modest size, so the predictions are useful for
  ranking and triage, not as a replacement for experimental ADMET measurements.
- The MPNN architecture does not accept molecules of more than 600 atoms.
"""
  _label = 'deeppurpose ligand property'
  stepsExecutionMode = params.STEPS_PARALLEL

  def _defineParams(self, form):
    form.addHidden(params.USE_GPU, params.BooleanParam, default=True,
                   label="Use GPU for execution: ",
                   help="This protocol has both CPU and GPU implementation.\
                                                 Select the one you want to use.")
    form.addHidden(params.GPU_LIST, params.StringParam, default='0', label="Choose GPU IDs",
                   help="Add a list of GPU devices that can be used")

    form.addSection(label='Input')
    iGroup = form.addGroup('Input Ligands')
    iGroup.addParam('useLibrary', params.BooleanParam, label='Use library as input : ', default=False,
                    help='Whether to use a SMI library SmallMoleculesLibrary object as input')
    iGroup.addParam('inputLibrary', params.PointerParam, pointerClass="SmallMoleculesLibrary",
                    label='Input library: ', condition='useLibrary', allowsNull=True,
                    help="Input Small molecules library to predict")
    iGroup.addParam('inputSmallMols', params.PointerParam, pointerClass="SetOfSmallMolecules",
                    label='Input small molecules: ', condition='not useLibrary', allowsNull=True,
                    help='Set of small molecules whose properties will be predicted')

    eGroup = form.addGroup('Endpoints')
    eGroup.addParam('endpoint', params.EnumParam, label='Property to predict: ', default=0,
                    choices=[label for _, label in ADMET_ENDPOINTS],
                    help='Property predicted by a DeepPurpose pretrained model. Models are '
                         'downloaded the first time they are used.\n'
                         'Some of these endpoints are classifications, and their score is a '
                         'probability, while others are regressions reported in the units of '
                         'their training set.')
    eGroup.addParam('architecture', params.EnumParam, label='Model architecture: ', default=0,
                    choices=ADMET_ARCHITECTURES,
                    help='Encoding of the molecules used by the model. Morgan fingerprints are '
                         'the cheapest and run comfortably on CPU, MPNN uses the molecular graph')
    eGroup.addParam('addEndpoint', params.LabelParam, label='Add endpoint: ',
                    help='Add the selected property to the list of properties to predict')
    eGroup.addParam('endpointList', params.TextParam, width=70, height=10,
                    default='', label='Properties to predict: ',
                    help='List of properties that will be predicted for each input molecule')

    form.addParallelSection(threads=4, mpi=1)

  # --------------------------- STEPS functions ------------------------------
  def _insertAllSteps(self):
    self._insertFunctionStep(self.downloadStep)
    if not self.useLibrary.get():
      self._insertFunctionStep(self.convertStep)
    self._insertFunctionStep(self.predictStep)
    self._insertFunctionStep(self.createOutputStep)

  def downloadStep(self):
    missing = [mName for mName in self.getModelNames() if not deeppurposePlugin.getModelDir(mName)]
    if not missing:
      return

    args = f'--models {" ".join(missing)} --outDir {deeppurposePlugin.getModelsDir()}'
    deeppurposePlugin.runScript(self, 'deeppurpose_download.py', args, env=DEEPPURPOSE_DIC,
                                cwd=self._getPath())

  def convertStep(self):
    smiDir = self.getInputSMIDir()
    if not os.path.exists(smiDir):
      os.makedirs(smiDir)

    molDir = self.copyInputMolsInDir()
    args = ' --multiFiles -iD "{}" --pattern "{}" -of smi --outputDir "{}"'. \
      format(molDir, '*', smiDir)
    pwchemPlugin.runScript(self, 'obabel_IO.py', args, env=OPENBABEL_DIC, cwd=smiDir)

  def predictStep(self):
    smisDic = self.getInputSMIs()

    argFile = os.path.abspath(self._getExtraPath('inputMols.tsv'))
    with open(argFile, 'w') as f:
      for molName, smi in smisDic.items():
        f.write(f'{molName}\t{smi}\n')

    modelDirs = [deeppurposePlugin.getModelDir(mName) for mName in self.getModelNames()]

    args = f'--inputTsv {argFile} --outFile {self.getPropertiesFile()} '
    args += f'--modelDirs {" ".join(modelDirs)} '
    args += f'--endpointNames {" ".join(self.getEndpointNames())} '

    deeppurposePlugin.runScript(self, 'deeppurpose_property.py', args, env=DEEPPURPOSE_DIC,
                                cwd=self._getPath(), gpuIdx=self.getGPUIdx())

  def createOutputStep(self):
    propDic = self.parsePropertiesFile(self.getPropertiesFile())
    endpoints = self.getEndpointNames()

    if not self.useLibrary.get():
      inSet = self.inputSmallMols.get()
      outputMols = inSet.createCopy(self._getPath(), copyInfo=True)

      for mol in inSet:
        nMol = mol.clone()
        molName = nMol.getMolName()

        for endpoint in endpoints:
          score = propDic.get(molName, {}).get(endpoint, 0.0)
          setattr(nMol, self.getScoreColumn(endpoint), Float(float(score)))

        outputMols.append(nMol)

      outputMols.updateMolClass()
      self._defineOutputs(outputSmallMolecules=outputMols)

    else:
      inLib = self.inputLibrary.get()
      mapDic = inLib.getLibraryMap(inverted=True, fullLine=True)
      oLibFile = self.saveLibraryOutput(endpoints, mapDic, propDic)

      outputLib = inLib.clone()
      outputLib.setFileName(oLibFile)
      outputLib.setHeaders(inLib.getHeaders() + [self.getScoreColumn(e) for e in endpoints])
      self._defineOutputs(outputLibrary=outputLib)

  # --------------------------- INFO functions ------------------------------
  def _validate(self):
    errors = []
    if not self.getEndpointLines():
      errors.append('No property selected. Choose a property and an architecture, and press '
                    '"Add endpoint" to add it to the list')

    for line in self.getEndpointLines():
      if len(line.split(SEP)) != 2:
        errors.append(f'Malformed property line: "{line}". It must be '
                      f'"<property>{SEP}<architecture>"')
    return errors

  def _summary(self):
    summ = []
    typesFile = self._getPath('endpointTypes.json')
    if os.path.exists(typesFile):
      with open(typesFile) as f:
        binaryDic = json.load(f)
      for endpoint, isBinary in sorted(binaryDic.items()):
        kind = 'probability' if isBinary else 'continuous value'
        summ.append(f'{endpoint}: {kind}')
    else:
      summ.append('No properties predicted yet')
    return summ

  def _citations(self):
    return ['Huang2020DeepPurpose']

  # --------------------------- WIZARD functions ------------------------------
  def createElementLine(self):
    """Summary line added by the AddElementWizard when "Add endpoint" is pressed"""
    return f'{self.getEnumText("endpoint")}{SEP}{self.getEnumText("architecture")}'

  # --------------------------- UTILS functions ------------------------------
  def getEndpointLines(self):
    return [line.strip() for line in self.endpointList.get('').split('\n') if line.strip()]

  def getEndpointSelections(self):
    """[(endpointPrefix, architecture)] of the properties added to the list"""
    labelToPrefix = {label: prefix for prefix, label in ADMET_ENDPOINTS}

    selections = []
    for line in self.getEndpointLines():
      label, architecture = [elem.strip() for elem in line.split(SEP)]
      selections.append((labelToPrefix[label], architecture))
    return selections

  def getModelNames(self):
    return [getADMETModelName(prefix, arch) for prefix, arch in self.getEndpointSelections()]

  def getEndpointNames(self):
    """Name used for each endpoint in the output files and attributes"""
    return [f'{prefix}_{arch}' for prefix, arch in self.getEndpointSelections()]

  def getScoreColumn(self, endpointName):
    return f'DeepPurpose_{endpointName}'

  def getGPUIdx(self):
    """Index passed as CUDA_VISIBLE_DEVICES. DeepPurpose picks CUDA whenever it is available,
    so hiding every device is what actually forces the CPU execution"""
    return getattr(self, params.GPU_LIST).get() if getattr(self, params.USE_GPU).get() else '-1'

  def copyInputMolsInDir(self):
    oDir = os.path.abspath(self._getTmpPath('inMols'))
    if not os.path.exists(oDir):
      os.makedirs(oDir)

    for mol in self.inputSmallMols.get():
      os.link(mol.getFileName(), os.path.join(oDir, os.path.split(mol.getFileName())[-1]))
    return oDir

  def getInputSMIDir(self):
    return os.path.abspath(self._getExtraPath('inputSMI'))

  def getInputSMIs(self):
    """Return the smi mapping dictionary {smiName: smi}"""
    smisDic = {}
    if not self.useLibrary.get():
      iDir = self.getInputSMIDir()
      for file in os.listdir(iDir):
        with open(os.path.join(iDir, file)) as f:
          smi, title = f.readline().split()
          smisDic[title] = smi.strip()
    else:
      smisDic = self.inputLibrary.get().getLibraryMap(inverted=True)

    return smisDic

  def getPropertiesFile(self):
    # Absolute: the script runs with cwd in the protocol path, so a relative path would nest
    return os.path.abspath(self._getPath('results.tsv'))

  def parsePropertiesFile(self, iFile):
    """Return a dictionary of the form {molName: {endpoint: score}}"""
    propDic = {}
    with open(iFile) as f:
      for line in f:
        molName, endpoint, score = line.strip().split('\t')
        propDic.setdefault(molName, {})[endpoint] = score
    return propDic

  def saveLibraryOutput(self, endpoints, mapDic, propDic):
    oLibFile = self._getPath('outputLibrary.smi')
    with open(oLibFile, 'w') as f:
      for molName, scoreDic in propDic.items():
        if molName in mapDic:
          scoresLine = [str(scoreDic.get(endpoint, "0.0")) for endpoint in endpoints]
          f.write("{}\t{}\n".format(mapDic[molName], '\t'.join(scoresLine)))
    return oLibFile
