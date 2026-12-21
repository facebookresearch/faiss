/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#include <faiss/factory_tools.h>

#include <map>

#include <faiss/IndexBinaryFlat.h>
#include <faiss/IndexBinaryHNSW.h>
#include <faiss/IndexBinaryIVF.h>
#include <faiss/IndexEDEN.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexIDMap.h>
#include <faiss/IndexIVFEDEN.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFPQFastScan.h>
#include <faiss/IndexIVFPQR.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/IndexLSH.h>
#include <faiss/IndexNSG.h>
#include <faiss/IndexPQFastScan.h>
#include <faiss/IndexPiPNN.h>
#include <faiss/IndexPreTransform.h>
#include <faiss/IndexRaBitQ.h>
#include <faiss/IndexRefine.h>

namespace faiss {

namespace {

const std::map<faiss::ScalarQuantizer::QuantizerType, std::string> sq_types = {
        {faiss::ScalarQuantizer::QT_8bit, "SQ8"},
        {faiss::ScalarQuantizer::QT_4bit, "SQ4"},
        // QT_8bit_uniform and QT_4bit_uniform have no round-trippable
        // index_factory string; the names below are synthetic identifiers used
        // for telemetry logging only.
        {faiss::ScalarQuantizer::QT_8bit_uniform, "SQ8u"},
        {faiss::ScalarQuantizer::QT_4bit_uniform, "SQ4u"},
        {faiss::ScalarQuantizer::QT_6bit, "SQ6"},
        {faiss::ScalarQuantizer::QT_fp16, "SQfp16"},
        {faiss::ScalarQuantizer::QT_bf16, "SQbf16"},
        {faiss::ScalarQuantizer::QT_fp8_e4m3, "SQfp8_e4m3"},
        {faiss::ScalarQuantizer::QT_8bit_direct_signed, "SQ8_direct_signed"},
        {faiss::ScalarQuantizer::QT_8bit_direct, "SQ8_direct"},
        {faiss::ScalarQuantizer::QT_0bit, "SQ0"},
        {faiss::ScalarQuantizer::QT_1bit_tqmse, "SQtqmse1"},
        {faiss::ScalarQuantizer::QT_2bit_tqmse, "SQtqmse2"},
        {faiss::ScalarQuantizer::QT_3bit_tqmse, "SQtqmse3"},
        {faiss::ScalarQuantizer::QT_4bit_tqmse, "SQtqmse4"},
        {faiss::ScalarQuantizer::QT_8bit_tqmse, "SQtqmse8"},
        {faiss::ScalarQuantizer::QT_2bit_tq, "SQtq2"},
        {faiss::ScalarQuantizer::QT_3bit_tq, "SQtq3"},
        {faiss::ScalarQuantizer::QT_4bit_tq, "SQtq4"},
        {faiss::ScalarQuantizer::QT_5bit_tq, "SQtq5"},
};

int get_hnsw_M(const faiss::IndexHNSW* index) {
    if (index->hnsw.cum_nneighbor_per_level.size() > 1) {
        return index->hnsw.cum_nneighbor_per_level[1] / 2;
    }
    // Avoid runtime error, just return 0.
    return 0;
}

int get_hnsw_M(const faiss::IndexBinaryHNSW* index) {
    if (index->hnsw.cum_nneighbor_per_level.size() > 1) {
        return index->hnsw.cum_nneighbor_per_level[1] / 2;
    }
    // Avoid runtime error, just return 0.
    return 0;
}

std::string eden_factory_string(
        const faiss::ScalarQuantizer& sq,
        faiss::EDENScaleType scale_type) {
    std::string result = "EDEN";
    if (sq.bits != 1) {
        result += std::to_string(sq.bits);
    }
    if (scale_type == faiss::EDENScaleType_BIASED) {
        result += "BIASED";
    }
    return result;
}

} // namespace

// Reference for reverse_index_factory:
// https://github.com/facebookresearch/faiss/blob/838612c9d7f2f619811434ec9209c020f44107cb/contrib/factory_tools.py#L81
std::string reverse_index_factory(const faiss::Index* index) {
    std::string prefix;
    if (dynamic_cast<const faiss::IndexFlat*>(index)) {
        return "Flat";
    } else if (
            const faiss::IndexIVF* ivf_index =
                    dynamic_cast<const faiss::IndexIVF*>(index)) {
        const faiss::Index* quantizer = ivf_index->quantizer;

        if (dynamic_cast<const faiss::IndexFlat*>(quantizer)) {
            prefix = "IVF" + std::to_string(ivf_index->nlist);
        } else if (
                const faiss::MultiIndexQuantizer* miq =
                        dynamic_cast<const faiss::MultiIndexQuantizer*>(
                                quantizer)) {
            prefix = "IMI" + std::to_string(miq->pq.M) + "x" +
                    std::to_string(miq->pq.nbits);
        } else if (
                const faiss::IndexHNSW* hnsw_index =
                        dynamic_cast<const faiss::IndexHNSW*>(quantizer)) {
            prefix = "IVF" + std::to_string(ivf_index->nlist) + "_HNSW" +
                    std::to_string(get_hnsw_M(hnsw_index));
        } else {
            prefix = "IVF" + std::to_string(ivf_index->nlist) + "(" +
                    reverse_index_factory(quantizer) + ")";
        }

        if (dynamic_cast<const faiss::IndexIVFFlat*>(ivf_index)) {
            return prefix + ",Flat";
        } else if (
                auto sq_index =
                        dynamic_cast<const faiss::IndexIVFScalarQuantizer*>(
                                ivf_index)) {
            return prefix + "," + sq_types.at(sq_index->sq.qtype);
        } else if (
                const faiss::IndexIVFPQR* ivfpqr_index =
                        dynamic_cast<const faiss::IndexIVFPQR*>(ivf_index)) {
            return prefix + ",PQ" + std::to_string(ivfpqr_index->pq.M) + "+" +
                    std::to_string(ivfpqr_index->refine_pq.M);
        } else if (
                const faiss::IndexIVFPQ* ivfpq_index =
                        dynamic_cast<const faiss::IndexIVFPQ*>(ivf_index)) {
            return prefix + ",PQ" + std::to_string(ivfpq_index->pq.M) + "x" +
                    std::to_string(ivfpq_index->pq.nbits);
        } else if (
                const faiss::IndexIVFPQFastScan* ivfpqfs_index =
                        dynamic_cast<const faiss::IndexIVFPQFastScan*>(
                                ivf_index)) {
            return prefix + ",PQ" + std::to_string(ivfpqfs_index->pq.M) + "x" +
                    std::to_string(ivfpqfs_index->pq.nbits) + "fs";
        } else if (
                const faiss::IndexIVFRaBitQ* ivfrabitq_index =
                        dynamic_cast<const faiss::IndexIVFRaBitQ*>(ivf_index)) {
            size_t nb_bits = ivfrabitq_index->rabitq.nb_bits;
            return prefix + ",RaBitQ" +
                    (nb_bits == 1 ? "" : std::to_string(nb_bits));
        } else if (
                const faiss::IndexIVFEDEN* ivf_eden =
                        dynamic_cast<const faiss::IndexIVFEDEN*>(ivf_index)) {
            return prefix + "," +
                    eden_factory_string(ivf_eden->sq, ivf_eden->scale_type);
        }
    } else if (
            const faiss::IndexPreTransform* pretransform_index =
                    dynamic_cast<const faiss::IndexPreTransform*>(index)) {
        if (pretransform_index->chain.size() != 1) {
            // Avoid runtime error, just return empty string for logging.
            return "";
        }
        const faiss::VectorTransform* vt = pretransform_index->chain.at(0);
        if (const faiss::OPQMatrix* opq_matrix =
                    dynamic_cast<const faiss::OPQMatrix*>(vt)) {
            prefix = "OPQ" + std::to_string(opq_matrix->M) + "_" +
                    std::to_string(opq_matrix->d_out);
        } else if (
                const faiss::ITQTransform* itq_transform =
                        dynamic_cast<const faiss::ITQTransform*>(vt)) {
            prefix = "ITQ" + std::to_string(itq_transform->itq.d_out);
        } else if (
                const faiss::PCAMatrix* pca_matrix =
                        dynamic_cast<const faiss::PCAMatrix*>(vt)) {
            assert(pca_matrix->eigen_power == 0);
            prefix = "PCA" +
                    std::string(pca_matrix->random_rotation ? "R" : "") +
                    std::to_string(pca_matrix->d_out);
        } else {
            // Avoid runtime error, just return empty string for logging.
            return "";
        }
        return prefix + "," + reverse_index_factory(pretransform_index->index);
    } else if (
            const faiss::IndexHNSW* hnsw_index =
                    dynamic_cast<const faiss::IndexHNSW*>(index)) {
        std::string hnsw_prefix =
                "HNSW" + std::to_string(get_hnsw_M(hnsw_index));
        const faiss::Index* storage = hnsw_index->storage;
        if (!storage || dynamic_cast<const faiss::IndexFlat*>(storage)) {
            return hnsw_prefix;
        }
        return hnsw_prefix + "," + reverse_index_factory(storage);
    } else if (
            const faiss::IndexNSG* nsg_index =
                    dynamic_cast<const faiss::IndexNSG*>(index)) {
        return "NSG" + std::to_string(nsg_index->nsg.R) + "," +
                reverse_index_factory(nsg_index->storage);
    } else if (
            const faiss::IndexPiPNN* pipnn_index =
                    dynamic_cast<const faiss::IndexPiPNN*>(index)) {
        return "PiPNN" + std::to_string(pipnn_index->pipnn.R) + "," +
                reverse_index_factory(pipnn_index->storage);
    } else if (
            const faiss::IndexRefine* refine_index =
                    dynamic_cast<const faiss::IndexRefine*>(index)) {
        return reverse_index_factory(refine_index->base_index) + ",Refine(" +
                reverse_index_factory(refine_index->refine_index) + ")";
    } else if (
            const faiss::IndexPQFastScan* pqfs_index =
                    dynamic_cast<const faiss::IndexPQFastScan*>(index)) {
        return std::string("PQ") + std::to_string(pqfs_index->pq.M) + "x" +
                std::to_string(pqfs_index->pq.nbits) + "fs";
    } else if (
            const faiss::IndexPQ* pq_index =
                    dynamic_cast<const faiss::IndexPQ*>(index)) {
        return std::string("PQ") + std::to_string(pq_index->pq.M) + "x" +
                std::to_string(pq_index->pq.nbits);
    } else if (
            const faiss::IndexLSH* lsh_index =
                    dynamic_cast<const faiss::IndexLSH*>(index)) {
        std::string result = "LSH";
        if (lsh_index->rotate_data) {
            result += "r";
        }
        if (lsh_index->train_thresholds) {
            result += "t";
        }
        return result;
    } else if (
            const faiss::IndexScalarQuantizer* sq_index =
                    dynamic_cast<const faiss::IndexScalarQuantizer*>(index)) {
        return sq_types.at(sq_index->sq.qtype);
    } else if (
            // IndexIDMap2 inherits IndexIDMap — check subclass first.
            const faiss::IndexIDMap2* idmap2 =
                    dynamic_cast<const faiss::IndexIDMap2*>(index)) {
        return std::string("IDMap2,") + reverse_index_factory(idmap2->index);
    } else if (
            const faiss::IndexIDMap* idmap =
                    dynamic_cast<const faiss::IndexIDMap*>(index)) {
        return std::string("IDMap,") + reverse_index_factory(idmap->index);
    } else if (
            const faiss::IndexRaBitQ* rabitq_index =
                    dynamic_cast<const faiss::IndexRaBitQ*>(index)) {
        size_t nb_bits = rabitq_index->rabitq.nb_bits;
        return "RaBitQ" +
                (nb_bits == 1 ? std::string() : std::to_string(nb_bits));
    } else if (
            const faiss::IndexEDEN* eden =
                    dynamic_cast<const faiss::IndexEDEN*>(index)) {
        return eden_factory_string(eden->sq, eden->scale_type);
    }
    // Avoid runtime error, just return empty string for logging.
    return "";
}

std::string reverse_index_factory(const faiss::IndexBinary* index) {
    std::string prefix;
    if (dynamic_cast<const faiss::IndexBinaryFlat*>(index)) {
        return "BFlat";
    } else if (
            const faiss::IndexBinaryIVF* ivf_index =
                    dynamic_cast<const faiss::IndexBinaryIVF*>(index)) {
        const faiss::IndexBinary* quantizer = ivf_index->quantizer;

        if (dynamic_cast<const faiss::IndexBinaryFlat*>(quantizer)) {
            return "BIVF" + std::to_string(ivf_index->nlist);
        } else if (
                const faiss::IndexBinaryHNSW* hnsw_index =
                        dynamic_cast<const faiss::IndexBinaryHNSW*>(
                                quantizer)) {
            return "BIVF" + std::to_string(ivf_index->nlist) + "_HNSW" +
                    std::to_string(get_hnsw_M(hnsw_index));
        }
        // Add further cases for BinaryIVF here.
    } else if (
            const faiss::IndexBinaryHNSW* hnsw_index =
                    dynamic_cast<const faiss::IndexBinaryHNSW*>(index)) {
        return "BHNSW" + std::to_string(get_hnsw_M(hnsw_index));
    }
    // Avoid runtime error, just return empty string for logging.
    return "";
}

} // namespace faiss
