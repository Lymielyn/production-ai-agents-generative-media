# production-ai-agents-generative-media

Learning to Generate Media with Nebius

## Homework 1 - Submitted 7th December 2026

### Issues spotted while working on Homework 1:
1) Page 2, 3 and 7 have a different art style than the other pages in the storybook. 

Due to time constraint and cost, I didn't experiment with the prompts/code further but will need to revisit and understand why it happened.

2) Page 9 - somehow the model combined the adult monkey and the zookeeper. So it ended up generating an adult monkey wearing the zookeeper's clothes.

3) Need to specify in the prompts to not include any logos or Japanese in the cards. Some pictures contain some characters that look like Chinese.

4) In page 4, the narration is that the zookeeper was trying to feed Punch-kun but what was generated seems like the opposite happened - Punch-kun is feeding the zookeeper.

5) The plush toy generated in page 8 looks a bit ... not like a plush toy. See `punch-kun-dev-batch/cards/8/illustration(8)`

6) The generated page 3 makes it look like Punch-kun's tail was not attached to his body. I'm also not convinced that Japanese macaques have such a long tail. The zookeeper's hands seem to be missing.

7) Punch-kun was supposed to be introduced to a new plush toy but page 5 illustrates a monkey befriending a child human which is not what the text is narrating.

## Homework 2 - Submitted 14th December 2026

Used the judge on page 9 of the storybook, previously generated in Module 1 Homework. It correctly identify the second point:

2) Page 9 - somehow the model combined the adult monkey and the zookeeper. So it ended up generating an adult monkey wearing the zookeeper's clothes.

The agent evaluated the image, tried to regenerate with different prompts but all 4 batches could not generate the correct image so no video was produced. See `punch_kun_media_generation.ipynb`

Might be worth trying differenr models or polish the prompts even more.