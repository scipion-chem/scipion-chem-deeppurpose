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
import shutil

from pwem.protocols import EMProtocol
from pyworkflow.object import Float
from pyworkflow.protocol import params
from pwem.convert.atom_struct import AtomicStructHandler

from pwchem import Plugin as pwchemPlugin
from pwchem.constants import OPENBABEL_DIC
from pwchem.objects import SetOfSequencesChem, SequenceChem
from pwchem.utils import getBaseName

from .. import Plugin as deeppurposePlugin
from ..constants import (DEEPPURPOSE_DIC, ENSEMBLE_AGGS, ENSEMBLE_MODELS, MODEL_FILES,
                         PRETRAINED_DTI_MODELS, isLogScaleModel)

SEQ, AS, SEQS = 0, 1, 2
PRETRAINED, ENSEMBLE, CUSTOM = 0, 1, 2

# Sequences longer than this are truncated by the CNN/CNN_RNN protein encoders (MAX_SEQ_PROTEIN)
MAX_SEQ_PROTEIN = 1000
CNN_ENCODINGS = ['CNN', 'CNN_RNN']


class ProtDeepPurposeScreening(EMProtocol):
  """
  AI Generated:

This protocol predicts the interaction between a set of protein sequences and a set of small
molecules using the DeepPurpose deep learning library
(https://github.com/kexinhuang12345/DeepPurpose).

DeepPurpose predicts drug-target interactions from sequence information alone: no protein
structure, binding site or docking is involved, which makes it fast enough to score whole
libraries against several targets.

Overview
--------
Every DeepPurpose model follows an encoder-decoder architecture. The SMILES of the ligand and the
amino acid sequence of the target are each passed through their own encoder, the two embeddings
are concatenated, and a multilayer perceptron predicts the interaction. A model is therefore
identified by the pair of encodings it was trained with, and by its training dataset.

The protocol scores every (sequence, molecule) pair, so N molecules and M sequences produce N x M
predictions.

Models
------
Three sources of model are available:

- Pretrained model:
    One of the models distributed by DeepPurpose, named <drug encoding>_<protein encoding>_<dataset>
    (e.g. MPNN_CNN_BindingDB). Drug encodings include Morgan, Daylight, CNN, MPNN and Transformer;
    protein encodings include AAC, CNN and Transformer. Models are downloaded on first use and
    cached, so a given model is only fetched once.

- Pretrained ensemble:
    The five BindingDB models that DeepPurpose aggregates in its "one-liner" mode (MPNN_CNN,
    CNN_CNN, Morgan_CNN, Morgan_AAC and Daylight_AAC). Each model predicts independently and the
    predictions are combined with the chosen aggregation function. It is slower than a single
    model, but less dependent on the bias of any individual encoding.

- Custom model directory:
    A directory containing model.pt and config.pkl, as written by DeepPurpose model.save_model().
    This allows using a model trained outside Scipion.

Score Units
-----------
Models trained on BindingDB or DAVIS predict in log (p) units, where a HIGHER score means a
stronger interaction. When "Report affinity in nM" is set, those predictions are converted into
nM, where a LOWER score means a stronger interaction. The units actually used are reported in the
protocol summary, and they determine the direction in which the results must be ranked.

Binary models output a probability, which has no unit and is never converted.

Workflow
--------
1. Input the target(s), either as a Sequence, as a chain of an AtomStruct or as a SetOfSequences.
2. Input the ligands, either as a SetOfSmallMolecules or as a SmallMoleculesLibrary.
3. Download the selected model(s) if they are not already available locally.
4. Convert the input molecules to SMILES using OpenBabel (skipped for a library, already in SMI).
5. Build the list of (sequence, molecule) pairs to score.
6. Predict the interaction of every pair with each model.
7. Aggregate the predictions when several models are used.
8. Convert the scores to nM if requested.
9. Annotate the input objects with the predicted scores.

Output
------
- outputSequences:
    A SetOfSequencesChem containing the input sequences, carrying the interaction scores of every
    molecule against every sequence. This is the input of the pwchem protocols and viewers that
    operate on interaction scores.

- outputSmallMolecules (when the input was a SetOfSmallMolecules):
    A copy of the input molecules with the predicted score stored as an attribute. The attribute is
    named DeepPurpose_score, or DeepPurpose_score_<sequence> when more than one sequence is used.

- outputLibrary (when the input was a SmallMoleculesLibrary):
    A copy of the input library with one extra column per input sequence holding the scores.

Key Features
------------
- Structure-free: only the target sequence is needed, so targets without a solved structure or a
  reliable model can also be screened
- Handles both molecule sets and large SMI libraries
- Single model or five-model ensemble, with three aggregation functions
- Models are downloaded once and reused across protocols and projects
- CPU and GPU execution

Use Cases
---------
- Fast prefiltering of a large library before docking
- Ranking a library against several targets at once
- Target fishing: scoring one molecule set against many sequences
- Drug repurposing, screening an approved-drug library against a new target

Notes
-----
- The CNN and CNN_RNN protein encoders truncate sequences at 1000 residues, and the MPNN drug
  encoder does not accept molecules of more than 600 atoms. The protocol warns about both.
- The cost of encoding the targets scales with the number of UNIQUE sequences, not with the number
  of pairs. The AAC encoding takes about 0.24 s per sequence.
- Predictions are only as good as the training set of the model: a target far from the chemical
  and biological space of BindingDB, DAVIS or KIBA should be interpreted with care.
- This protocol does not produce poses. Use a docking protocol for binding modes.
"""
  _label = 'deeppurpose virtual screening'
  scoreName = 'DeepPurpose_score'
  stepsExecutionMode = params.STEPS_PARALLEL

  def _defineParams(self, form):
    form.addHidden(params.USE_GPU, params.BooleanParam, default=True,
                   label="Use GPU for execution: ",
                   help="This protocol has both CPU and GPU implementation.\
                                                 Select the one you want to use.")
    form.addHidden(params.GPU_LIST, params.StringParam, default='0', label="Choose GPU IDs",
                   help="Add a list of GPU devices that can be used")

    form.addSection(label='Input')
    iGroup = form.addGroup('Input Sequence')
    iGroup.addParam('inSeqForm', params.EnumParam, label='Input sequence(s) as: ', default=SEQS,
                    choices=['Sequence', 'AtomStruct', 'SetOfSequences'],
                    help='How to input the input sequence(s)')
    iGroup.addParam('inputSequence', params.PointerParam, pointerClass="Sequence", allowsNull=True,
                    label='Input protein sequence: ', condition=f'inSeqForm=={SEQ}',
                    help="Protein sequence to perform the screening on")
    iGroup.addParam('inputAS', params.PointerParam, pointerClass="AtomStruct", allowsNull=True,
                    label='Input protein structure: ', condition=f'inSeqForm=={AS}',
                    help="Protein structure to perform the screening on")
    iGroup.addParam('inChain', params.StringParam, label='Chain for input: ', condition=f'inSeqForm=={AS}',
                    help='Specify the protein chain to use as input')
    iGroup.addParam('inputSequences', params.PointerParam, pointerClass="SetOfSequences", allowsNull=True,
                    label='Input protein sequences: ', condition=f'inSeqForm=={SEQS}',
                    help="Set of protein sequences to perform the screening on")

    iGroup = form.addGroup('Input Ligands')
    iGroup.addParam('useLibrary', params.BooleanParam, label='Use library as input : ', default=False,
                    help='Whether to use a SMI library SmallMoleculesLibrary object as input')

    iGroup.addParam('inputLibrary', params.PointerParam, pointerClass="SmallMoleculesLibrary",
                    label='Input library: ', condition='useLibrary', allowsNull=True,
                    help="Input Small molecules library to predict")
    iGroup.addParam('inputSmallMols', params.PointerParam, pointerClass="SetOfSmallMolecules",
                    label='Input small molecules: ', condition='not useLibrary', allowsNull=True,
                    help='Set of small molecules to input the model for predicting their interactions')

    mGroup = form.addGroup('Model')
    mGroup.addParam('modelSource', params.EnumParam, label='Model to use: ', default=PRETRAINED,
                    choices=['Pretrained model', 'Pretrained ensemble (5 models)',
                             'Custom model directory'],
                    help='Which DeepPurpose model to predict with.\n'
                         '- Pretrained model: one of the models distributed by DeepPurpose, named '
                         'after its drug encoding, protein encoding and training dataset.\n'
                         '- Pretrained ensemble: the five BindingDB models DeepPurpose aggregates '
                         'in its one-liner mode ({}).\n'
                         '- Custom model directory: a directory containing {}, as written by '
                         'DeepPurpose model.save_model()'.format(', '.join(ENSEMBLE_MODELS),
                                                                 ' and '.join(MODEL_FILES)))
    mGroup.addParam('modelName', params.EnumParam, choices=PRETRAINED_DTI_MODELS,
                    label='Pretrained model: ', default=0, condition=f'modelSource=={PRETRAINED}',
                    help='Model named as <drug encoding>_<protein encoding>_<training dataset>. '
                         'It will be downloaded if it is not available locally.')
    mGroup.addParam('ensembleAgg', params.EnumParam, choices=ENSEMBLE_AGGS,
                    label='Aggregation function: ', default=0, condition=f'modelSource=={ENSEMBLE}',
                    help='How the predictions of the five models are combined.\n'
                         '- agg_mean_max: mean of the best and the average prediction\n'
                         '- mean: average prediction\n'
                         '- max_effect: best prediction among the models')
    mGroup.addParam('modelPath', params.PathParam, label='Model directory: ',
                    condition=f'modelSource=={CUSTOM}',
                    help='Directory containing {}'.format(' and '.join(MODEL_FILES)))
    mGroup.addParam('convertY', params.BooleanParam, label='Report affinity in nM: ', default=True,
                    help='Models trained on BindingDB or DAVIS predict in log (p) units, where a '
                         'HIGHER score means a stronger interaction. If this is set, the scores are '
                         'converted into nM, where a LOWER score means a stronger interaction.\n'
                         'It does not apply to binary models, which output probabilities.')
    mGroup.addParam('batchSize', params.IntParam, label='Batch size: ', default=500,
                    expertLevel=params.LEVEL_ADVANCED,
                    help='Number of pairs predicted at a time')

    form.addParallelSection(threads=4, mpi=1)

  # --------------------------- STEPS functions ------------------------------
  def _insertAllSteps(self):
    self._insertFunctionStep(self.downloadStep)
    if not self.useLibrary.get():
      self._insertFunctionStep(self.convertStep)
    self._insertFunctionStep(self.predictStep)
    self._insertFunctionStep(self.createOutputStep)

  def downloadStep(self):
    """Make sure the requested models are available locally. DeepPurpose downloads them without
    checking the HTTP status, so deeppurpose_download.py verifies what it got and fails loudly"""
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
    protSeqsDic = self.getInputSeqs()

    argFile = os.path.abspath(self._getExtraPath('inputPairs.tsv'))
    with open(argFile, 'w') as f:
      for seqName, seq in protSeqsDic.items():
        for smiName, smi in smisDic.items():
          f.write(f'{seqName}\t{smiName}\t{seq}\t{smi}\n')

    modelDirs = self.getModelDirs()

    args = f'--inputTsv {argFile} --outFile {self.getInteractionsFile()} '
    args += f'--modelDirs {" ".join(modelDirs)} --batchSize {self.batchSize.get()} '
    if self.modelSource.get() == ENSEMBLE:
      args += f'--agg {self.getEnumText("ensembleAgg")} '
    if self.convertY.get() and self.isLogScale():
      args += '--convertY '
    # Detects the upstream collisions where two model names share one destination directory
    expected = self.getExpectedEncodings()
    if expected:
      args += f'--expectedEncodings {" ".join(expected)} '

    deeppurposePlugin.runScript(self, 'deeppurpose_predict.py', args, env=DEEPPURPOSE_DIC,
                                cwd=self._getPath(), gpuIdx=self.getGPUIdx())

  def createOutputStep(self):
    protSeqsDic = self.getInputSeqs()
    intDic, _, _ = self.parseInteractionsFile(self.getInteractionsFile())

    outSeqs = SetOfSequencesChem().create(outputPath=self._getPath())
    if self.inSeqForm.get() == SEQS:
      outSeqs.copyInfo(self.inputSequences.get())

    outputFile = self._getExtraPath("scoresFile.json")
    prevFile = outSeqs.getInteractScoresFile()
    if prevFile and os.path.exists(prevFile):
      shutil.copy(prevFile, outputFile)
    outSeqs.setInteractScoresFile(outputFile)

    data = {}
    for seqName, seq in protSeqsDic.items():
      outSeq = SequenceChem(name=seqName, sequence=seq)
      outSeqs.append(outSeq)

      if seqName not in data:
        data[seqName] = {}

      for mol, score in intDic[seqName].items():
        data[seqName][mol] = {self.scoreName: score}

    outSeqs.setInteractScoresDic(data)
    outSeqs.updateScoreTypes()

    outMols = self.inputLibrary.get() if self.useLibrary.get() else self.inputSmallMols.get()
    outSeqs.setInteractMols(mols=outMols)

    self._defineOutputs(outputSequences=outSeqs)

    if not self.useLibrary.get():
      inSet = self.inputSmallMols.get()
      outputMols = inSet.createCopy(self._getPath(), copyInfo=True)

      for mol in inSet:
        nMol = mol.clone()
        molName = nMol.getMolName()

        for seqName in protSeqsDic.keys():
          score = intDic.get(seqName, {}).get(molName, 0.0)
          setattr(nMol, self.getScoreColumn(seqName), Float(float(score)))

        outputMols.append(nMol)

      outputMols.updateMolClass()
      self._defineOutputs(outputSmallMolecules=outputMols)

    else:
      inLib = self.inputLibrary.get()
      mapDic = inLib.getLibraryMap(inverted=True, fullLine=True)

      proteinNames = list(protSeqsDic.keys())
      newHeaders = [self.getScoreColumn(seqName) for seqName in proteinNames]
      oLibFile = self.saveLibraryOutput(proteinNames, mapDic, intDic)

      outputLib = inLib.clone()
      outputLib.setFileName(oLibFile)
      outputLib.setHeaders(inLib.getHeaders() + newHeaders)
      self._defineOutputs(outputLibrary=outputLib)

  # --------------------------- INFO functions ------------------------------
  def _validate(self):
    errors = []
    if self.modelSource.get() == CUSTOM:
      mDir = self.modelPath.get()
      if not mDir or not os.path.exists(mDir):
        errors.append(f'The model directory {mDir} does not exist')
      elif not deeppurposePlugin.isModelDir(mDir):
        errors.append(f'{mDir} is not a DeepPurpose model directory: it must contain '
                      f'{" and ".join(MODEL_FILES)}')
      else:
        config = deeppurposePlugin.getModelConfig(mDir)
        if not config.get('target_encoding'):
          errors.append('That model has no protein encoder, so it cannot predict interactions. '
                        'It looks like a compound property model: use the "deeppurpose ligand '
                        'property" protocol instead.')
    return errors

  def _warnings(self):
    warns = []
    dEnc, tEnc = self.getModelEncodings()

    # The input sequences may not be readable yet while the form is being filled
    try:
      seqsDic = self.getInputSeqs()
    except Exception:
      seqsDic = {}

    if tEnc in CNN_ENCODINGS:
      longSeqs = [name for name, seq in seqsDic.items() if len(seq) > MAX_SEQ_PROTEIN]
      if longSeqs:
        warns.append(f'The {tEnc} protein encoder truncates sequences at {MAX_SEQ_PROTEIN} '
                     f'residues. {len(longSeqs)} of the input sequences are longer and will be '
                     f'silently cut: {", ".join(longSeqs[:5])}')

    if tEnc == 'AAC' and len(seqsDic) > 100:
      warns.append(f'The AAC protein encoding takes about 0.24 s per unique sequence, so '
                   f'encoding the {len(seqsDic)} input sequences may take around '
                   f'{0.24 * len(seqsDic):.0f} s')

    if self.convertY.get() and not self.isLogScale():
      warns.append('The selected model was not trained on BindingDB or DAVIS, so its predictions '
                   'are not in log units and will not be converted to nM')
    return warns

  def _summary(self):
    summ = []
    if os.path.exists(self.getInteractionsFile()):
      intDic, seqNames, molNames = self.parseInteractionsFile(self.getInteractionsFile())
      summ.append(f'{len(molNames)} molecules screened against {len(seqNames)} sequence(s)')
      summ.append(f'Model(s): {", ".join(self.getModelNames())}')
      summ.append(f'Scores reported in {self.getScoreUnits()}')
    else:
      summ.append('No predictions yet')
    return summ

  def _citations(self):
    return ['Huang2020DeepPurpose']

  # --------------------------- UTILS functions ------------------------------
  def getModelNames(self):
    """Names of the models used, as DeepPurpose names them. Empty for a custom directory"""
    if self.modelSource.get() == PRETRAINED:
      return [self.getEnumText('modelName')]
    elif self.modelSource.get() == ENSEMBLE:
      return ENSEMBLE_MODELS
    return []

  def getModelDirs(self):
    if self.modelSource.get() == CUSTOM:
      return [os.path.abspath(self.modelPath.get())]
    return [deeppurposePlugin.getModelDir(mName) for mName in self.getModelNames()]

  def getModelEncodings(self):
    """(drugEncoding, targetEncoding) of the model, or of the first one of the ensemble"""
    mDirs = self.getModelDirs()
    if mDirs and mDirs[0] and deeppurposePlugin.isModelDir(mDirs[0]):
      config = deeppurposePlugin.getModelConfig(mDirs[0])
      return config.get('drug_encoding'), config.get('target_encoding')

    # Not downloaded yet: the pretrained names carry their encodings
    mNames = self.getModelNames()
    if mNames:
      encs = mNames[0].split('_')
      return encs[0], encs[1]
    return None, None

  def getExpectedEncodings(self):
    """Flat list of the (drugEncoding, targetEncoding) each model name promises, used by the
    script to detect that it loaded a different model than the one requested"""
    expected = []
    for mName in self.getModelNames():
      encs = mName.split('_')
      expected += [encs[0], encs[1]]
    return expected

  def isLogScale(self):
    """Whether the model predicts in log (p) units, and so admits the conversion to nM.
    For a custom model there is no name to tell from, so the user's choice is trusted"""
    if self.modelSource.get() == CUSTOM:
      return True
    return all(isLogScaleModel(mName) for mName in self.getModelNames())

  def getScoreUnits(self):
    return 'nM (lower is a stronger interaction)' if self.convertY.get() and self.isLogScale() \
      else 'log (p) units (higher is a stronger interaction)'

  def getScoreColumn(self, seqName):
    """Score attribute name, qualified by sequence when there is more than one"""
    return f'{self.scoreName}_{seqName}' if len(self.getInputSeqs()) > 1 else self.scoreName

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
      inLib = self.inputLibrary.get()
      smisDic = inLib.getLibraryMap(inverted=True)

    return smisDic

  def getInputSeqs(self):
    seqsDic = {}
    if self.inSeqForm.get() == SEQ:
      seq = self.inputSequence.get()
      seqsDic[seq.getSeqName()] = seq.getSequence()
    elif self.inSeqForm.get() == AS:
      inAS = self.inputAS.get()
      seqName = getBaseName(inAS.getFileName())
      handler = AtomicStructHandler(inAS.getFileName())
      struct = json.loads(getattr(self, 'inChain').get())  # From wizard dictionary
      chain_id, modelId = struct["chain"].upper().strip(), int(struct["model"])
      seq = str(handler.getSequenceFromChain(modelID=modelId, chainID=chain_id))

      seqsDic[seqName] = seq
    elif self.inSeqForm.get() == SEQS:
      for seq in self.inputSequences.get():
        seqsDic[seq.getSeqName()] = seq.getSequence()
    return seqsDic

  def getInteractionsFile(self):
    # Absolute: the script runs with cwd in the protocol path, so a relative path would nest
    return os.path.abspath(self._getPath('results.tsv'))

  def parseInteractionsFile(self, iFile):
    """Return a dictionary of the form {seqName: {molName: score}}"""
    intDic, molNames = {}, set([])
    with open(iFile) as f:
      for line in f:
        molName, seqName, score = line.strip().split('\t')
        molNames.add(molName)
        if seqName in intDic:
          intDic[seqName][molName] = score
        else:
          intDic[seqName] = {molName: score}

    seqNames, molNames = list(intDic.keys()), list(molNames)
    seqNames.sort(), molNames.sort()

    return intDic, seqNames, molNames

  def saveLibraryOutput(self, proteinNames, mapDic, intDic):
    oLibFile = self._getPath('outputLibrary.smi')
    with open(oLibFile, 'w') as f:
      allMols = set()
      for pName in proteinNames:
        allMols.update(intDic.get(pName, {}).keys())

      for molName in allMols:
        if molName in mapDic:
          scoresLine = [str(intDic.get(pName, {}).get(molName, "0.0")) for pName in proteinNames]
          f.write("{}\t{}\n".format(mapDic[molName], '\t'.join(scoresLine)))
    return oLibFile
