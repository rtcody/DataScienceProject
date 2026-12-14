import pandas as pd
import sys
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
import numpy as np 
import evaluation
from evaluation import load_eval_data, describe,evaluate, success_target,save_results, plot_results,RESULTS,METRICS,K
from baseline import BASELINES
from sklearn.mixture import GaussianMixture

# K = 10, 10 songs to output
# METRICS = ["hit_rate", "precision", "recall", "f1"]
#RESULTS = ROOT / "results" // path to save results to 

#To get graphs and run tests: python src/GM_recommender.py
#To test on a song: python src/GM_recommender.py <track_id>

FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo", "mode", "duration_ms"]

# other attributes
GENRE_FEAT = 'genre_l1'
ID_FEAT = 'track_id'
ARTIST_FEAT = 'artist_name'
TRACK_FEAT = 'track_name'

# same weights as k means 
FEATURE_WEIGHTS = {'danceability' : 1,
    'energy' : 1,
    'loudness' : 1,
    'speechiness' : 1,
    'acousticness' : 1,
    'instrumentalness': 1,
    'valence' : 1,
    'tempo' : 2, 
    'mode' : 1,
    'duration_ms' : 1


    }

SEED = 69

NUM_COMP =  12 # scored highest in tests, had little effect, performance looks to decrease as comp increase



#after manual test on min probability, had little to no effect on model performance,
MINIMUM_PROBABILITY = .2

#had TREMENDOUS effect on performance, adding genre in increased model performance incredibily, 
#lines up with both kmeans weight and knn weight
GENRE_WEIGHT = 4



class GMRecommender: 
    def __init__(self,songs,num_comp = NUM_COMP,genre_counted =True, min_probability = MINIMUM_PROBABILITY,genre_weight = GENRE_WEIGHT):
        #remove songs missing features and duplicates. resetting index as well.
        songs = songs.dropna(subset=FEATURES)
        songs = songs.drop_duplicates(ID_FEAT)
        self.songs = songs.reset_index(drop = True)
        self.num_components = num_comp
        self.min_probability = min_probability

        self.track_ids = self.songs[ID_FEAT].to_numpy()
        self.row_of_track = {}
        #number all the tracks

        for row, track_id in enumerate(self.track_ids):
            self.row_of_track[track_id] = row
        self.k = K
        self.cache_of_recs = {}

        scaler = StandardScaler()
        x = self.songs[FEATURES]
        self.scaled_feats = scaler.fit_transform(x)

        if genre_weight > 0 and genre_counted: 
            genres = pd.get_dummies(self.songs[GENRE_FEAT]).to_numpy()
            self.scaled_feats = np.hstack([self.scaled_feats, genre_weight*genres])

        # Adjust weights
        for feat, weight in FEATURE_WEIGHTS.items():
            column  = FEATURES.index(feat)
            self.scaled_feats[:, column] *= weight

        self.gm = GaussianMixture(n_components= self.num_components,random_state=SEED, 
                                   n_init= 5, covariance_type= 'full',max_iter=400)
        self.gm = self.gm.fit(self.scaled_feats)

        # get probabilites that song belongs in each group and 
        self.probas = self.gm.predict_proba(self.scaled_feats)
        self.comp_of_row = self.probas.argmax(axis=1)

        self.rows_in_comp = {}
        for c in range(self.num_components):
            #is group c the top group T/F
            is_top_g = self.comp_of_row == c
            #is it greater than min prob or equal to T/F
            is_likely = self.probas[:,c] >= self.min_probability
            # give the position of the true ones if either is likely or is top group
            self.rows_in_comp[c] = np.flatnonzero(is_likely | is_top_g)

    def comp_canidatates(self,component): 
        return self.rows_in_comp[component]

    def recommend(self, song_id):

                #song is real
        if song_id in self.row_of_track:

            #song has already been searched
            if song_id in self.cache_of_recs:
                return self.cache_of_recs[song_id]
            
            song_row = self.row_of_track[song_id]
            component = self.comp_of_row[song_row]
            canidate_rows = self.comp_canidatates(component)

            #compute distances from origional song to other songs within same group
            distances = metrics.euclidean_distances(self.scaled_feats[[song_row]],
                                                    self.scaled_feats[canidate_rows])[0]
            closest_songs = canidate_rows[np.argsort(distances)]

            recommendations = []
            for row in closest_songs: 
                if row != song_row:
                    recommendations.append(self.track_ids[row])
                if len(recommendations) == self.k:
                    break

            # cache recommendations incase someone inputs same song again
            self.cache_of_recs[song_id] = recommendations
            return recommendations

        #song is not in data
        else:
            return []

    def table(self, songids ): 
        #names of songs and aritsts for a set of track ids

        #table to list songs by id
        data = self.songs.set_index(ID_FEAT)
        cols_showed = [TRACK_FEAT,ARTIST_FEAT,GENRE_FEAT]
        output_table = data.loc[list(songids), cols_showed]

        
        output_table = output_table.reset_index()# turns song id to normal col

        groups = [] 
        for song in songids:
            groups.append(self.comp_of_row[self.row_of_track[song]])
        output_table['group'] = groups
        return output_table

def print_recs(song_id, data): 
    gm = GMRecommender(data.pool)
    print('Input Song: ' )
    print(gm.table([song_id]))
    recs = gm.recommend(song_id)
    output =gm.table(recs)

    #ground truth to see if recs were any good
    ground_truth_songs = data.truth.get(song_id, ())
    is_correct = []

    for song in recs: 
        is_song_right = song in ground_truth_songs# if song is in ground truth
        is_correct.append(is_song_right) # good rec or bad rec

    #add to output
    output['Good Recommendation'] = is_correct
    print(f'Top 10 Recommendations ({NUM_COMP} groups)')
    print(output.drop(columns = ID_FEAT).to_string())



if __name__ == "__main__":
    data = load_eval_data()

    #input a song get 10 recs
    if len(sys.argv) > 1: 
        print_recs(sys.argv[1], data)
        sys.exit()

    #else evaluate kmean rec

    evaluation.RESULTS = RESULTS / 'gm_results'
    evaluation.RESULTS.mkdir(parents=True, exist_ok=True)

    describe(data)

    #score on val and test songs 
    gm6 = GMRecommender(data.pool,6)
    gm12 = GMRecommender(data.pool,12)
    gm24= GMRecommender(data.pool,24)
    gm6nog= GMRecommender(data.pool,6,False)
    models = { **BASELINES, 
              'GM(comp 6 No Genre)' : gm6nog.recommend,
              'GM(comp 6)' : gm6.recommend,
              'GM(comp 12)' : gm12.recommend,
              'GM(comp 24)' : gm24.recommend}
    results = evaluate(models,data)
    print(f'-------Gaussian Mixture Models vs Baselines-------')
    print(results)
    save_results(results, 'GM')

    #see if it scores higher than 85% and plot results
    target = success_target(results, BASELINES)
    plot_results(results,BASELINES,target,name='GM',show=False)
    print(f'All plots saved to {evaluation.RESULTS}')


'''
Initial test to set the num_comp to start, looks like 12 had lowest BIC and AIC so going w that for now
data = load_eval_data()

x = data.pool[FEATURES]

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

gm2 = GaussianMixture(
            n_components=2,
            n_init=5,
            covariance_type= 'full',
            random_state=SEED,
            max_iter=400

)

gm4 = GaussianMixture(
            n_components=4,
            n_init=5,
            covariance_type= 'full',
            random_state=SEED,
            max_iter=400

)

gm6 = GaussianMixture(
            n_components=6,
            n_init=5,
            covariance_type= 'full',
            random_state=SEED,
            max_iter=400

)

gm8 = GaussianMixture(
            n_components=8,
            n_init=5,
            covariance_type= 'full',
            random_state=SEED,
            max_iter=400

)

gm10 = GaussianMixture(
            n_components=10,
            n_init=5,
            covariance_type= 'full',
            random_state=SEED,
            max_iter=400

)

gm12 = GaussianMixture(
            n_components=12,
            n_init=5,
            covariance_type= 'full',
            random_state=SEED,
            max_iter=400

)


gm2.fit(x_scaled)
gm4.fit(x_scaled)
gm6.fit(x_scaled)
gm8.fit(x_scaled)
gm10.fit(x_scaled)
gm12.fit(x_scaled)



gm_table = pd.DataFrame({
    'Components': [2,4,6,8,10,12],
    'BIC' : [gm2.bic(x_scaled),gm4.bic(x_scaled),gm6.bic(x_scaled),
             gm8.bic(x_scaled),gm10.bic(x_scaled),gm12.bic(x_scaled)
],
    'AIC' : [gm2.aic(x_scaled),gm4.aic(x_scaled),gm6.aic(x_scaled),
             gm8.aic(x_scaled),gm10.aic(x_scaled),gm12.aic(x_scaled)],
    'Converged?' : [gm2.converged_,gm4.converged_,gm6.converged_,
                    gm8.converged_,gm10.converged_,gm12.converged_],


})

print(gm_table)

   Components            BIC            AIC  Converged?
0           2  533391.129026  532133.015175        True
1           4  287429.044617  284904.700051        True
2           6  178250.385173  174459.809892        True
3           8  180835.880379  175779.074383        True
4          10  180334.709504  174011.672794        True
5          12  169079.820176  161490.552751        True
'''