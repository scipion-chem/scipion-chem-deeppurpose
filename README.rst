====================================
DeepPurpose scipion plugin
====================================

**Documentation under development, sorry for the inconvenience**

Scipion framework plugin for the use of tools provided by the DeepPurpose deep learning library
(https://github.com/kexinhuang12345/DeepPurpose).

Protocols
=========

- **deeppurpose virtual screening**: predicts the interaction between a set of protein sequences
  and a set of small molecules (or a SMI library) using one of the DeepPurpose pretrained models,
  or the aggregation of the five BindingDB models DeepPurpose provides. Models are named after
  their drug encoding, protein encoding and training dataset (e.g. ``MPNN_CNN_BindingDB``). A
  model trained elsewhere with ``model.save_model()`` can be used by pointing the protocol at its
  directory.

- **deeppurpose ligand property**: predicts ADMET and physicochemical properties (solubility,
  blood-brain barrier penetration, Caco-2 permeability, CYP inhibition, half-life, clearance,
  lipophilicity, P-gp inhibition, plasma protein binding, clinical toxicity, ...) of a set of
  small molecules, adding one attribute per property so the molecules can be filtered afterwards
  with the pwchem filtering protocols.

Notes
=====

- Models are downloaded from the Harvard Dataverse the first time they are used, and stored
  inside ``DEEPPURPOSE_HOME``. The five ensemble models are downloaded at installation time, so a
  default screening needs no network access.
- Predictions of models trained on BindingDB or DAVIS are in log (p) units, where a higher score
  is a stronger interaction. The protocol can convert them to nM, where a lower score is a
  stronger interaction. The units used are stated in the protocol summary.
- DeepPurpose also implements drug-drug, protein-protein and protein function prediction. Those
  modules are not wrapped: they have no pretrained weights, no benchmark, and their models are
  not symmetric in their two inputs.

===================
Install this plugin
===================

You will need to use `3.0.0 <https://github.com/I2PC/scipion/releases/tag/v3.0>`_ version of Scipion
to run these protocols. To install the plugin, you have two options:

- **Stable version**

.. code-block::

      scipion installp -p scipion-chem-deeppurpose

OR

  - through the **plugin manager** by launching Scipion and following **Configuration** >> **Plugins**

- **Developer's version**

1. Download repository:

.. code-block::

            git clone https://github.com/scipion-chem/scipion-chem-deeppurpose.git

2. Install:

.. code-block::

            scipion installp -p path_to_scipion-chem-deeppurpose --devel

- **Binary files**

DeepPurpose is installed in a conda environment by the plugin installation.

- **Tests**

To check the installation, simply run the following Scipion tests:

.. code-block::

     scipion3 tests deeppurpose.tests.test_deeppurpose.TestDeepPurposeScreening
     scipion3 tests deeppurpose.tests.test_deeppurpose.TestDeepPurposeLigandProperty

===============
Buildbot status
===============

Status devel version:

.. image:: http://scipion-test.cnb.csic.es:9980/badges/bioinformatics_devel.svg

Status production version:

.. image:: http://scipion-test.cnb.csic.es:9980/badges/bioinformatics_prod.svg
