# This is a sample Python script.
# self-avoiding random walk :
# potential outcomes: 1) Escape!( to reach city edges and go outside). 2) Dead end!
# Question: Probability of outcomes?
import sys
import random
import stddraw
n = int(sys.argv[1])
trials = int(sys.argv[2])
dead_ends = 0

for t in range(trials):
    city = [[False] * n for i in range(n)]
    # to start from center:
    x = n//2
    y = n//2
    stddraw.point(x,y)
    while  0 < x < n-1 and 0 < y < n-1:
        if city[x-1][y] and city[x+1][y] and city[x][y-1] and city[x][y+1]:
            dead_ends += 1
            break
        city[x][y] = True
        r = random.random()
        if r < 0.25:
            if not city[x][y+1]:
                city[x][y+1] = True
                y+=1
        elif r < 0.5:
            if not city[x+1][y]:
                city[x+1][y] = True
                x+=1
        elif r < 0.75:
            if not city[x-1][y]:
                city[x-1][y] = True
                x-=1
        elif r < 1:
            if not city[x][y-1]:
                city[x][y-1] = True
                y-=1
print("dead end probability: ",100*dead_ends/trials)









