#ifndef BPOSD_H
#define BPOSD_H

#include <vector>
#include <memory>
#include <iterator>
#include <cmath> 
#include <limits>

#include "bp.hpp"
#include "sort.hpp"
#include "util.hpp"
#include "gf2sparse_linalg.hpp"
#include "osd_exact.hpp"

namespace ldpc::osd{


enum OsdMethod{
    OSD_OFF,
    OSD_0,
    EXHAUSTIVE,
    COMBINATION_SWEEP
};


class OsdDecoder{
    public:
        OsdMethod osd_method;
        int osd_order;
        int k, bit_count, check_count;
        ldpc::bp::BpSparse& pcm;
        std::vector<double>& channel_probabilities;
        std::vector<uint8_t> osd0_decoding;
        std::vector<uint8_t> osdw_decoding;
        std::vector<std::vector<uint8_t>> osd_candidate_strings;
        std::vector<int> column_ordering;
        ldpc::gf2sparse_linalg::RowReduce<ldpc::bp::BpEntry>* LuDecomposition;

        // Exact fast paths (osd_exact.hpp). `exact_fast_paths = false` forces the sparse LU path; the
        // results are the same either way.
        bool exact_fast_paths = true;
        ExactOsd exact_osd;
        // the settings the candidate strings were built with by osd_setup
        OsdMethod setup_method = OSD_OFF;
        int setup_order = -1;
        uint64_t setup_structure_edits = 0;
        // log(1/p) of the channel probabilities they were computed from
        std::vector<double> exact_weights, exact_weights_probabilities;
        
        OsdDecoder(
            ldpc::bp::BpSparse& parity_check_matrix,
            OsdMethod osd_method,
            int osd_order,
            std::vector<double>& channel_probs):
            pcm(parity_check_matrix),
            channel_probabilities(channel_probs)    
        {

            this->bit_count = this->pcm.n;
            this->check_count = this->pcm.m;

            this->osd_order = osd_order;
            this->osd_method = osd_method;

            this->osd_setup();


        }

        int osd_setup(){

            this->osd_candidate_strings.clear();
            this->setup_method = this->osd_method;
            this->setup_order = this->osd_order;
            this->setup_structure_edits = this->pcm.structure_edits;
            
            if(this->osd_method == OSD_OFF) return 0;

            this->LuDecomposition = new ldpc::gf2sparse_linalg::RowReduce<ldpc::bp::BpEntry>(this->pcm);
            this->column_ordering.resize(this->pcm.n);
            int osd_candidate_string_count;
            this->LuDecomposition->rref(false,true); 
            this->k = this->pcm.n - this->LuDecomposition->rank;

            if(this->osd_method == OSD_0 || this->osd_order==0){
                return 1;
            }

            if(this->osd_method == EXHAUSTIVE){
                osd_candidate_string_count = pow(2,this->osd_order);
                for(int i=1; i<osd_candidate_string_count; i++){
                    this->osd_candidate_strings.push_back(ldpc::util::decimal_to_binary_reverse(i,k));
                }
            }

            if(this->osd_method == COMBINATION_SWEEP){
                for(int i=0; i<k; i++) {
                    std::vector<uint8_t> osd_candidate;
                    osd_candidate.resize(k,0);
                    osd_candidate[i]=1; 
                    this->osd_candidate_strings.push_back(osd_candidate);
                }

                for(int i = 0; i<this->osd_order;i++){
                    for(int j = 0; j<this->osd_order; j++){
                        if(j<=i) continue;
                        std::vector<uint8_t> osd_candidate;
                        osd_candidate.resize(k,0);
                        osd_candidate[i]=1;
                        osd_candidate[j]=1; 
                        this->osd_candidate_strings.push_back(osd_candidate);
                    }
                }

            }
            return 1;
        }

        ~OsdDecoder(){
            delete this->LuDecomposition;
        };


        /**
         * The decoding of the sparse LU path below, computed by ExactOsd, into osd0_decoding and
         * osdw_decoding. Returns false, changing nothing, where the fast path does not apply: no
         * solution for the syndrome, syndrome entries other than 0 and 1, channel probabilities outside
         * (0, 1], or a matrix or OSD settings changed since osd_setup. Expects column_ordering to be set.
         */
        bool exact_decode(std::vector<uint8_t>& syndrome) {
            if(this->osd_method == OSD_OFF) return false;
            if(static_cast<int>(syndrome.size()) != this->pcm.m) return false;
            for(auto s: syndrome) if(s > 1) return false;
            this->exact_osd.prepare(this->pcm);

            if(this->osd_order == 0){
                if(!this->exact_osd.osd0(this->column_ordering, syndrome, this->osd0_decoding)) return false;
                this->osdw_decoding = this->osd0_decoding;
                return true;
            }

            if(this->setup_method != this->osd_method || this->setup_order != this->osd_order ||
               this->setup_structure_edits != this->pcm.structure_edits) return false;
            if(this->exact_weights_probabilities != this->channel_probabilities){
                this->exact_weights_probabilities = this->channel_probabilities;
                this->exact_weights.resize(this->channel_probabilities.size());
                for(size_t i = 0; i < this->channel_probabilities.size(); i++){
                    this->exact_weights[i] = log(1/this->channel_probabilities[i]);
                }
            }
            if(static_cast<int>(this->exact_weights.size()) != this->pcm.n) return false;
            for(double w: this->exact_weights) if(!(w >= 0 && w < std::numeric_limits<double>::infinity())) return false;

            ExactOsd::Sweep sweep = ExactOsd::Sweep::NONE;
            if(this->osd_method == COMBINATION_SWEEP) sweep = ExactOsd::Sweep::COMBINATION;
            else if(this->osd_method == EXHAUSTIVE) sweep = ExactOsd::Sweep::EXHAUSTIVE;
            return this->exact_osd.search(this->column_ordering, syndrome, this->exact_weights, sweep, this->osd_order,
                                          this->k, this->osd0_decoding, this->osdw_decoding);
        }

        std::vector<uint8_t>& decode(std::vector<uint8_t>& syndrome, std::vector<double>& log_prob_ratios) {

            ldpc::sort::soft_decision_col_sort(log_prob_ratios, this->column_ordering,bit_count);

            if(this->exact_fast_paths && this->exact_decode(syndrome)){
                return this->osd_order == 0 ? this->osd0_decoding : this->osdw_decoding;
            }

            if(this->osd_order == 0){
                this->osd0_decoding = this->osdw_decoding =  this->LuDecomposition->fast_solve(syndrome,this->column_ordering);
                return this->osd0_decoding;
            }

            //row reduce the matrix according to the new column ordering
            this->LuDecomposition->rref(false,true,this->column_ordering);

            // find the OSD0 solution
            this->osd0_decoding = this->osdw_decoding = LuDecomposition->lu_solve(syndrome);

            // this->osd0_decoding = this->LuDecomposition->fast_solve(syndrome,this->column_ordering);

            // if(osd_order==0){
            //     return this->osd0_decoding;
            // }

            double candidate_weight, osd_min_weight;

            osd_min_weight=0;
            for(int i=0; i<this->pcm.n; i++){
                if(this->osd0_decoding[i]==1){
                    osd_min_weight+=log(1/this->channel_probabilities[i]);
                }
            }

            std::vector<int> non_pivot_columns;
            std::vector<ldpc::gf2sparse::GF2Entry*> delete_entries;
            for(int i = this->LuDecomposition->rank; i<this->pcm.n; i++){
                int col = this->LuDecomposition->cols[i];
                non_pivot_columns.push_back(col);
                
                for(auto& e: this->LuDecomposition->U.iterate_column(col)){
                    delete_entries.push_back(&e);
                }
            }

            for (auto e: delete_entries){
                this->LuDecomposition->U.remove(*e);
            }
            
            for(auto& candidate_string: this->osd_candidate_strings){

                auto t_syndrome = syndrome;
                int col_index = 0;
                for(int col: non_pivot_columns){
                    if(candidate_string[col_index]==1){
                        for(auto& e: this->pcm.iterate_column(col)){
                            t_syndrome[e.row_index] ^= 1;
                        }
                    }
                    col_index++;
                }

                auto candidate_solution = this->LuDecomposition->lu_solve(t_syndrome);
                for(int i=0; i<k; i++){
                    candidate_solution[non_pivot_columns[i]]=candidate_string[i];
                }
                candidate_weight=0;
                for(int i=0; i<this->pcm.n; i++){
                    if(candidate_solution[i]==1){
                        candidate_weight+=log(1/this->channel_probabilities[i]);
                    }
                }
                if(candidate_weight<osd_min_weight){
                    osd_min_weight = candidate_weight;
                    
                    this->osdw_decoding = candidate_solution;

                }

            }

            return this->osdw_decoding;

        }

};

}//end osd namespace


#endif