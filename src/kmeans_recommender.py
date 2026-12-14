import pandas as pd
import sys
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
import numpy as np 
import evaluation
from evaluation import load_eval_data, describe,evaluate, success_target,save_results, plot_results,RESULTS,METRICS,K
from baseline import BASELINES

# K = 10, 10 songs to output
# METRICS = ["hit_rate", "precision", "recall", "f1"]
#RESULTS = ROOT / "results" // path to save results to 

#To get graphs and run tests: python src/kmeans_recommender.py
#To test on specific songs: python src/kmeans_recommender.py <track_id>


FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo", "mode", "duration_ms"]

# other attributes
GENRE_FEAT = 'genre_l1'
ID_FEAT = 'track_id'
ARTIST_FEAT = 'artist_name'
TRACK_FEAT = 'track_name'


SEED = 69

NUM_CLUSTERS = 4 # number of clusters imma use for kmeans after testing

#messing around with how much each feature matters in performance
#increased tempo weight because usually what gives the song its vibe imo
#looks to give it a decent bump in performance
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

GENRE_WEIGHT = 4 # had biggest impact on performance on par w knn and gm, same weight for genre

class KmeansRecommender: 
    def __init__(self,songs,num_clusters = NUM_CLUSTERS,genre_counted = True,genre_weight = GENRE_WEIGHT):
        #remove songs missing features and duplicates. resetting index as well.
        songs = songs.dropna(subset=FEATURES)
        songs = songs.drop_duplicates(ID_FEAT)
        self.songs = songs.reset_index(drop = True)

        self.track_ids = self.songs[ID_FEAT].to_numpy()
        self.row_of_track = {}
        #number all the tracks
        for row, track_id in enumerate(self.track_ids):
            self.row_of_track[track_id] = row
        self.k = K
        self.cache_of_recs = {}
        #apply standard scaler and transform. 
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
        



        self.kmeans = KMeans(n_clusters=num_clusters, random_state=SEED, n_init =5)
        self.kmeans =self.kmeans.fit(self.scaled_feats)
        self.cluster_of_row = self.kmeans.labels_

        # dict that going to contain songs as key to the cluster they in as the value
        self.rows_in_cluster = {}

        #dict where key is the cluster and value are row of the songs in it
        for c in range(num_clusters): 
            self.rows_in_cluster[c] = np.flatnonzero(self.cluster_of_row == c)

    def cluster_canidates(self, cluster):
        return self.rows_in_cluster[cluster]

    def recommend(self, song_id):
        #recommend 10 songs
        
        #song is real
        if song_id in self.row_of_track:

            #song has already been searched
            if song_id in self.cache_of_recs:
                return self.cache_of_recs[song_id]
            
            song_row = self.row_of_track[song_id]
            cluster = self.cluster_of_row[song_row]
            canidate_rows = self.cluster_canidates(cluster)


            #compute distances from origional song to other songs within same cluster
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

        clusters = [] 
        for song in songids:
            clusters.append(self.cluster_of_row[self.row_of_track[song]])
        output_table['cluster'] = clusters
        return output_table


def print_recs(song_id, data): 
    km = KmeansRecommender(data.pool)
    print('Input Song: ' )
    print(km.table([song_id]))
    recs = km.recommend(song_id)
    output = km.table(recs)

    #ground truth to see if recs were any good
    ground_truth_songs = data.truth.get(song_id, ())
    is_correct = []

    for song in recs: 
        is_song_right = song in ground_truth_songs# if song is in ground truth
        is_correct.append(is_song_right) # good rec or bad rec

    #add to output
    output['Good Recommendation'] = is_correct
    print(f'Top 10 Recommendations ({NUM_CLUSTERS} clusters)')
    print(output.drop(columns = ID_FEAT).to_string())



if __name__ == "__main__":
    data = load_eval_data()

    #input a song get 10 recs
    if len(sys.argv) > 1: 
        print_recs(sys.argv[1], data)
        sys.exit()

    #else evaluate kmean rec

    evaluation.RESULTS = RESULTS / 'kmeans_results'
    evaluation.RESULTS.mkdir(parents=True, exist_ok=True)

    describe(data)

    #score on val and test songs 
    km4nog = KmeansRecommender(data.pool,4,False)

    km4 = KmeansRecommender(data.pool,4)
    km8 = KmeansRecommender(data.pool,8)
    km16 = KmeansRecommender(data.pool,16)

    models = { **BASELINES, 
              'Kmeans (k=4 No Genre)' : km4nog.recommend,
              'Kmeans (k=4)' : km4.recommend,
              'Kmeans (k=8)' : km8.recommend,
              'Kmeans (k=16)' : km16.recommend
              }
    results = evaluate(models,data)
    print('-------Kmeans vs Baselines-------')
    print(results)
    save_results(results, 'Kmeans')

    #see if it scores higher than 85% and plot results
    target = success_target(results, BASELINES)
    plot_results(results,BASELINES,target,name='kmeans',show=False)
    print(f'All plots saved to {evaluation.RESULTS}')
        


'''
Everything within here below is from origional tests to decide number of clusters
Leaving it here to look back on

clean_tracks = pd.read_csv('data/processed/tracks_clean.csv')

x = clean_tracks[FEATURES]

#Need to scale the data to prevent certrian attributes 
# from having strong influence on the cluster making

scaler = StandardScaler()

x_scaled = scaler.fit_transform(x)


#expirementing w dif k means and a small sample of data
# that way it does not take forever to run

x_scaled_sample = x_scaled[0:10000]

kmeans2 = KMeans(n_clusters=2, random_state=67, n_init =5)
kmeans4 = KMeans(n_clusters=4, random_state=67, n_init =5)
kmeans6 = KMeans(n_clusters=6, random_state=67, n_init =5)
kmeans8 = KMeans(n_clusters=8, random_state=67, n_init =5)
kmeans10 = KMeans(n_clusters=10, random_state=67, n_init =5)
kmeans12 = KMeans(n_clusters=12, random_state=67, n_init =5)


kmeans2.fit(x_scaled_sample)
kmeans4.fit(x_scaled_sample)
kmeans6.fit(x_scaled_sample)
kmeans8.fit(x_scaled_sample)
kmeans10.fit(x_scaled_sample)
kmeans12.fit(x_scaled_sample)

sil_score_table = pd.DataFrame(
    {
        'k' : [2, 4, 6, 8, 10, 12],
        'silhouette_score' : [
            metrics.silhouette_score(x_scaled_sample, kmeans2.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans4.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans6.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans8.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans10.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans12.labels_)
                            ],
        'inertia' : [
            kmeans2.inertia_,
            kmeans4.inertia_,
            kmeans6.inertia_,
            kmeans8.inertia_,
            kmeans10.inertia_,
            kmeans12.inertia_
                     ]
    }
)


#Reused code to get sil score for dif sample sizes by just changing 
# sample size and renaming the title of chart, forgot to change it for 100k samples whoops
# not planning to rerun it since it takes long just over title 
plt.plot(sil_score_table['k'], sil_score_table['silhouette_score'])
plt.xticks(sil_score_table['k'])
plt.title('Silhouette Scores for Different K Values')
plt.xlabel('K Value')
plt.ylabel('Silhouette Score')
plt.show()

plt.plot(sil_score_table['k'],sil_score_table['inertia'])
plt.xticks(sil_score_table['k'])
plt.title('Inertia for Different K Values')
plt.xlabel('K Value')
plt.ylabel('Inertia')
plt.show()
'''

