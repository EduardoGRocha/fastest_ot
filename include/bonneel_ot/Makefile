# Upstream implementation by Nicolas Bonneel.
# Source: https://github.com/nbonneel/network_simplex
# This directory contains a copy with changes for integration into fastestOT.

main: main.cpp full_bipartitegraph.h network_simplex_simple.h
	g++ -std=c++11 -Ofast -march=native -fno-signed-zeros -fno-trapping-math -fopenmp -openmp -frename-registers -funroll-loops main.cpp -o transport
#g++ -std=c++11 -Ofast -march=native -fno-signed-zeros -fno-trapping-math -fopenmp -frename-registers -funroll-loops -D_GLIBCXX_PARALLEL main.cpp