#!/bin/bash

####
#a) Define slurm job parameters
####

#SBATCH --job-name=resnet_model_1.0_hard_triplets

#resources:

#SBATCH --cpus-per-task=4
# the job can use and see 4 CPUs (from max 24).

#SBATCH --partition=week
# the slurm partition the job is queued to.

#SBATCH --mem-per-cpu=6G
# the job will need 12GB of memory equally distributed on 4 cpus.  (251GB are available in total on one node)

#SBATCH --gres=gpu:4
#the job can use and see 1 GPUs (4 GPUs are available in total on one node)

#SBATCH --time=6-23
# the maximum time the scripts needs to run
# "minutes:seconds", "hours:minutes:seconds", "days-hours", "days-hours:minutes" and "days-hours:minutes:seconds"



#SBATCH --error=job.%J.err
# write the error output to job.*jobID*.err

#SBATCH --output=job.%J.out
# write the standard output to job.*jobID*.out

#SBATCH --mail-type=ALL
#write a mail if a job begins, ends, fails, gets requeued or stages out

#SBATCH --mail-user=niclas.griesshaber@student.uni-tuebingen.de
# your mail address

#SBATCH --nodes=1
# temporary disk space

####
#b) copy all needed data to the jobs scratch folder
####

cp /home/griesshaber/Bachelorarbeit/data/MegaDepth.zip /scratch/$SLURM_JOB_ID/
cd /scratch/$SLURM_JOB_ID/
unzip MegaDepth.zip
cd

####
#c) Execute your tensorflow code in a specific singularity container
#d) Write your checkpoints to your home directory, so that you still have them if your job fails
#cnn_minst.py <model save path> <mnist data path>
####

singularity exec --nv /common/singularityImages/TCML-CUDA11_6_TF2_7_1_PT1_10_2.simg /home/griesshaber/anaconda3/envs/pytorch/bin/python /home/griesshaber/Bachelorarbeit/code/MegaDepth/slurm_scripts/resnet_model_1.0_hard_triplets/resnet_model_1.0_hard_triplets.py 128 100 16 150 100 1 True True

echo DONE!

