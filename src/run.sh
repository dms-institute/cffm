export OMP_NUM_THREADS=${TH:-3} OPENBLAS_NUM_THREADS=${TH:-3} FC_FACTS=big
python3 -X faulthandler "$@"
