#!/bin/bash
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/scis_f_mpl}
case "${1:-quick}" in
 theory) "$PYTHON" theory/numbers_all.py ;;
 learning) "$PYTHON" code/recompute_L.py ;;
 figure1) "$PYTHON" figures/make_fig_scene.py ;;
 figure2|figure4) figures/build_tikz.sh ;;
 figure3) "$PYTHON" figures/make_fig_cdl.py ;;
 figure5) "$PYTHON" figures/make_fig_results.py ;;
 figure6) "$PYTHON" figures/make_fig_codebook.py ;;
 figures) "$PYTHON" figures/make_fig_scene.py; "$PYTHON" figures/make_fig_cdl.py; "$PYTHON" figures/make_fig_results.py; "$PYTHON" figures/make_fig_codebook.py; figures/build_tikz.sh ;;
 tables) "$PYTHON" figures/table1.py; figures/build_tables.sh ;;
 smoke_train) SCIS_MNIST_WORK=${SCIS_MNIST_WORK:-/tmp/scis_L_mnist} "$PYTHON" code/mnist/train_entry.py --steps 250 ;;
 train_mnist) SCIS_MNIST_WORK=${SCIS_MNIST_WORK:-/tmp/scis_L_mnist} "$PYTHON" code/mnist/train_entry.py --seed 73171001 --distance 0.59 ;;
 train_cifar) SCIS_CIFAR_DATA=${SCIS_CIFAR_DATA:-/tmp/scis_cifar} "$PYTHON" code/cifar/src/train_single.py --arm C --seed 51024101 --device "${DEVICE:-cuda}" ;;
 train_cifar_cdl) SCIS_CIFAR_DATA=${SCIS_CIFAR_DATA:-/tmp/scis_cifar} "$PYTHON" code/cifar_cdl/src/train_single.py --arm C --seed 51024101 --device "${DEVICE:-cuda}" ;;
 quick) bash run_all.sh theory; bash run_all.sh learning; bash run_all.sh figures ;;
 check) "$PYTHON" checks/check_numbers.py ;;
 *) echo 'Targets: theory learning figures tables smoke_train quick check figure1 figure2 figure3 figure4 figure5 figure6 train_mnist train_cifar train_cifar_cdl' >&2; exit 2 ;;
esac
