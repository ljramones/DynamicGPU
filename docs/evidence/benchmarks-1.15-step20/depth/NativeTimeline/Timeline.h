#pragma once
#include "ggml.h"
#include <string>
void timeline_setup(const std::string &model,const std::string &out);
bool timeline_graph(ggml_tensor *,bool,void *);
void timeline_begin(const std::string &request,int trial,int index);
void timeline_end();
void timeline_flush();
